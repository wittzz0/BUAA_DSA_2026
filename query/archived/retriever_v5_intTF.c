#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ============================================================
 * retriever_v5_intTF.c
 * Deferred normalization + combined scoring pass + minimal data structures
 * Key optimizations:
 *   - Arena allocator (single large malloc, bump pointer)
 *   - Store sentence sparse vectors as (uint32_t index, uint16_t tf) + precomputed float norm
 *   - Query vector normalized once; scoring = dot(q_norm, s_raw) / s_norm
 *   - Single-pass tokenize + dictionary insert
 *   - fread entire files
 *   - Counting sort for dict indices (bounded integers)
 *   - Skip sentences with 0 semantic overlap early
 *   - No cleanup at exit (let OS reclaim)
 *   - Inline scoring loop with restrict
 * ============================================================ */

/* ---- Configuration ---- */
#define HASH_SIZE      131071   /* prime, for dictionary hash table */
#define STOP_HASH_SIZE 2039     /* prime, for stopword hash table */
#define ARENA_SIZE     (64 * 1024 * 1024)  /* 64 MB arena */

/* ---- Character classification table ---- */
static unsigned char char_flags[256];
#define CF_SPACE  1
#define CF_PUNCT  2
#define CF_UPPER  4
#define CF_DIGIT  8
#define CF_VOWEL  16
#define CF_SEP    32  /* separator for tokenization: space or (punct and not apostrophe) */

static void init_char_flags(void) {
    for (int i = 0; i < 256; i++) {
        char_flags[i] = 0;
        if (i == ' ' || i == '\t' || i == '\n' || i == '\r' || i == '\f' || i == '\v')
            char_flags[i] |= CF_SPACE;
        if ((i >= 33 && i <= 47) || (i >= 58 && i <= 64) ||
            (i >= 91 && i <= 96) || (i >= 123 && i <= 126))
            char_flags[i] |= CF_PUNCT;
        if (i >= 'A' && i <= 'Z') char_flags[i] |= CF_UPPER;
        if (i >= '0' && i <= '9') char_flags[i] |= CF_DIGIT;
        if (i == 'a' || i == 'e' || i == 'i' || i == 'o' || i == 'u')
            char_flags[i] |= CF_VOWEL;
    }
    for (int i = 0; i < 256; i++) {
        if ((char_flags[i] & CF_SPACE) || ((char_flags[i] & CF_PUNCT) && i != '\''))
            char_flags[i] |= CF_SEP;
    }
}

/* ---- Arena allocator ---- */
static char *arena_base;
static char *arena_ptr;
static char *arena_end;

static void arena_init(void) {
    arena_base = (char *)malloc(ARENA_SIZE);
    arena_ptr = arena_base;
    arena_end = arena_base + ARENA_SIZE;
}

static inline void *arena_alloc(int size) {
    /* Align to 8 bytes */
    size = (size + 7) & ~7;
    char *p = arena_ptr;
    arena_ptr += size;
    return p;
}

/* ---- Stopword hash table (open addressing, linear probing) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
} StopEntry;

static StopEntry stop_table[STOP_HASH_SIZE];

static unsigned int djb2_hash(const char *str) {
    unsigned int hash = 5381;
    while (*str)
        hash = ((hash << 5) + hash) + (unsigned char)*str++;
    return hash;
}

static unsigned int djb2_hash_n(const char *str, int len) {
    unsigned int hash = 5381;
    for (int i = 0; i < len; i++)
        hash = ((hash << 5) + hash) + (unsigned char)str[i];
    return hash;
}

static void load_stopwords(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) return;
    char buf[256];
    while (fscanf(f, "%255s", buf) == 1) {
        unsigned int h = djb2_hash(buf);
        unsigned int idx = h % STOP_HASH_SIZE;
        while (stop_table[idx].word) {
            idx = (idx + 1) % STOP_HASH_SIZE;
        }
        int len = strlen(buf);
        char *w = (char *)arena_alloc(len + 1);
        memcpy(w, buf, len + 1);
        stop_table[idx].word = w;
        stop_table[idx].hash = h;
    }
    fclose(f);
}

static inline int is_stopword_n(const char *word, int len, unsigned int h) {
    unsigned int idx = h % STOP_HASH_SIZE;
    while (stop_table[idx].word) {
        if (stop_table[idx].hash == h &&
            strncmp(stop_table[idx].word, word, len) == 0 &&
            stop_table[idx].word[len] == '\0')
            return 1;
        idx = (idx + 1) % STOP_HASH_SIZE;
    }
    return 0;
}

/* ---- Dictionary hash table (open addressing with linear probing) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    int index;
} DictEntry;

static DictEntry *dict_table;  /* HASH_SIZE entries */
static int dict_size = 0;

static void dict_init(void) {
    dict_table = (DictEntry *)arena_alloc(HASH_SIZE * sizeof(DictEntry));
    memset(dict_table, 0, HASH_SIZE * sizeof(DictEntry));
}

/* Insert word into dictionary; returns index. word must be already in arena. */
static inline int dict_insert(const char *word, int len, unsigned int h) {
    unsigned int idx = h % HASH_SIZE;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h &&
            strncmp(dict_table[idx].word, word, len) == 0 &&
            dict_table[idx].word[len] == '\0')
            return dict_table[idx].index;
        idx = (idx + 1) % HASH_SIZE;
    }
    /* New entry */
    char *w = (char *)arena_alloc(len + 1);
    memcpy(w, word, len);
    w[len] = '\0';
    dict_table[idx].word = w;
    dict_table[idx].hash = h;
    dict_table[idx].index = dict_size;
    return dict_size++;
}

static inline int dict_lookup(const char *word, int len, unsigned int h) {
    unsigned int idx = h % HASH_SIZE;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h &&
            strncmp(dict_table[idx].word, word, len) == 0 &&
            dict_table[idx].word[len] == '\0')
            return dict_table[idx].index;
        idx = (idx + 1) % HASH_SIZE;
    }
    return -1;
}

/* ---- Sparse vector with integer TF (deferred normalization) ---- */
typedef struct {
    int *indices;       /* sorted dict indices */
    unsigned short *tf; /* term frequency for each index */
    int nnz;
    float norm;         /* precomputed L2 norm = sqrt(sum(tf[i]^2)) */
} SparseTFVec;

/* ---- Sentence data ---- */
typedef struct {
    const char *orig;       /* pointer into doc_orig (original casing) */
    int orig_len;           /* length including delimiter char (which is zeroed in doc) */
    SparseTFVec semantic;
    double struct_norm[7];  /* min-max normalized structural vector */
} Sentence;

static Sentence *sentences;
static int sentence_count = 0;

/* ---- Temporary buffers for tokenization + dict building ---- */
/* We process one sentence at a time, collect dict indices, then build the sparse vector */
static int *tmp_indices;   /* temporary buffer for dict indices per sentence */
static int tmp_cap;

/* ---- Counting sort for small int arrays ---- */
/* Use counting sort when dict_size is known. For sentences, indices are in [0, dict_size). */

/* ---- Output buffer ---- */
static char out_buf[1 << 20];
static int out_pos = 0;

static void flush_out(void) {
    if (out_pos > 0) {
        fwrite(out_buf, 1, out_pos, stdout);
        out_pos = 0;
    }
}

static inline void out_str(const char *s, int len) {
    if (out_pos + len + 1 > (int)sizeof(out_buf)) flush_out();
    memcpy(out_buf + out_pos, s, len);
    out_pos += len;
    out_buf[out_pos++] = '\n';
}

/* ---- Structural vector computation ---- */
/* Uses the word list from tokenization (lowercased words for lengths/vowels)
   and the original text for punct/upper/digit density */

typedef struct {
    int word_count;
    int *word_lengths;  /* length of each valid word */
    /* We also store per-word vowel counts to avoid re-scanning */
    int *vowel_counts;
} TokenInfo;

static void compute_structural_vector(const TokenInfo *ti, const char *orig_text, int orig_len, double *vec) {
    int n = ti->word_count;
    if (n == 0) {
        memset(vec, 0, 7 * sizeof(double));
        return;
    }
    double total_len = 0, total_len_sq = 0, total_vowel_ratio = 0;
    for (int i = 0; i < n; i++) {
        int wlen = ti->word_lengths[i];
        total_len += wlen;
        total_len_sq += (double)wlen * wlen;
        total_vowel_ratio += (double)ti->vowel_counts[i] / wlen;
    }
    double avg_len = total_len / n;
    double variance = total_len_sq / n - avg_len * avg_len;
    double avg_vowel = total_vowel_ratio / n;

    int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
    for (int i = 0; i < orig_len; i++) {
        unsigned char c = orig_text[i];
        if (c == '\0') continue; /* null terminator from sentence split */
        if (!(char_flags[c] & CF_SPACE)) {
            effective_chars++;
            if (char_flags[c] & CF_PUNCT) punct_count++;
            if (char_flags[c] & CF_UPPER) upper_count++;
            if (char_flags[c] & CF_DIGIT) digit_count++;
        }
    }
    vec[0] = avg_len;
    vec[1] = variance;
    vec[2] = (double)n;
    vec[3] = avg_vowel;
    vec[4] = effective_chars > 0 ? (double)punct_count / effective_chars : 0;
    vec[5] = effective_chars > 0 ? (double)upper_count / effective_chars : 0;
    vec[6] = effective_chars > 0 ? (double)digit_count / effective_chars : 0;
}

static void minmax_normalize(const double *vec, double *out) {
    double mn = vec[0], mx = vec[0];
    for (int i = 1; i < 7; i++) {
        if (vec[i] < mn) mn = vec[i];
        if (vec[i] > mx) mx = vec[i];
    }
    double range = mx - mn;
    if (range == 0) {
        memset(out, 0, 7 * sizeof(double));
        return;
    }
    double inv_range = 1.0 / range;
    for (int i = 0; i < 7; i++) out[i] = (vec[i] - mn) * inv_range;
}

static inline double cosine_similarity_7(const double *a, const double *b) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < 7; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0 || nb == 0) return 0;
    return dot / sqrt(na * nb);
}

/* ---- Scoring ---- */
typedef struct {
    int index;
    double score;
} ScoreEntry;

static inline int heap_less(const ScoreEntry *a, const ScoreEntry *b) {
    if (a->score != b->score) return a->score < b->score;
    return a->index > b->index;
}

static void heap_sift_down(ScoreEntry *heap, int size, int i) {
    while (1) {
        int smallest = i;
        int l = 2 * i + 1;
        int r = 2 * i + 2;
        if (l < size && heap_less(&heap[l], &heap[smallest])) smallest = l;
        if (r < size && heap_less(&heap[r], &heap[smallest])) smallest = r;
        if (smallest == i) break;
        ScoreEntry tmp = heap[i]; heap[i] = heap[smallest]; heap[smallest] = tmp;
        i = smallest;
    }
}

static void heap_sift_up(ScoreEntry *heap, int i) {
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (heap_less(&heap[i], &heap[parent])) {
            ScoreEntry tmp = heap[i]; heap[i] = heap[parent]; heap[parent] = tmp;
            i = parent;
        } else break;
    }
}

static int score_compare(const void *a, const void *b) {
    const ScoreEntry *sa = (const ScoreEntry *)a;
    const ScoreEntry *sb = (const ScoreEntry *)b;
    if (sb->score > sa->score) return 1;
    if (sb->score < sa->score) return -1;
    return sa->index - sb->index;
}

/* ---- Main ---- */
int main(void) {
    init_char_flags();
    arena_init();

    load_stopwords("stopList.txt");

    /* Read document */
    FILE *f = fopen("document.txt", "r");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *doc = (char *)arena_alloc(fsize + 1);
    fsize = fread(doc, 1, fsize, f);
    doc[fsize] = '\0';
    fclose(f);

    /* Keep original copy for structural vector (original casing) */
    char *doc_orig = (char *)arena_alloc(fsize + 1);
    memcpy(doc_orig, doc, fsize + 1);

    /* Read query + params */
    char query[10000];
    double alpha;
    int K;
    fgets(query, sizeof(query), stdin);
    int qlen = strlen(query);
    if (qlen > 0 && query[qlen - 1] == '\n') query[--qlen] = '\0';
    scanf("%lf", &alpha);
    scanf("%d", &K);

    /* ---- Split sentences ---- */
    /* Count sentences first for allocation */
    int max_sentences = 1;
    for (int i = 0; i < (int)fsize; i++) {
        if (doc[i] == '.' || doc[i] == '?' || doc[i] == '!' || doc[i] == '\n')
            max_sentences++;
    }
    sentences = (Sentence *)arena_alloc(max_sentences * sizeof(Sentence));
    sentence_count = 0;

    {
        int start = 0;
        for (int i = 0; i < (int)fsize; i++) {
            if (doc[i] == '.' || doc[i] == '?' || doc[i] == '!' || doc[i] == '\n') {
                doc[i] = '\0';
                int len = i - start + 1; /* includes the now-null delimiter position */
                if (len > 0) {
                    Sentence *s = &sentences[sentence_count];
                    s->orig = doc_orig + start;
                    s->orig_len = len;
                    s->semantic.indices = NULL;
                    s->semantic.tf = NULL;
                    s->semantic.nnz = 0;
                    s->semantic.norm = 0.0f;
                    sentence_count++;
                }
                start = i + 1;
            }
        }
        if (start < (int)fsize) {
            Sentence *s = &sentences[sentence_count];
            s->orig = doc_orig + start;
            s->orig_len = (int)fsize - start;
            s->semantic.indices = NULL;
            s->semantic.tf = NULL;
            s->semantic.nnz = 0;
            s->semantic.norm = 0.0f;
            sentence_count++;
        }
    }

    /* Initialize dictionary */
    dict_init();

    /* Temporary buffer for collecting dict indices during tokenization */
    tmp_cap = 4096;
    tmp_indices = (int *)arena_alloc(tmp_cap * sizeof(int));

    /* Temporary buffers for token info (reusable across sentences) */
    int ti_cap = 1024;
    int *ti_word_lengths = (int *)arena_alloc(ti_cap * sizeof(int));
    int *ti_vowel_counts = (int *)arena_alloc(ti_cap * sizeof(int));

    /* ---- Process each sentence: tokenize + build dictionary + build sparse vector + structural vector ---- */
    /* We do everything in one pass per sentence */
    char lower_buf[256]; /* reusable buffer for lowercased word */

    /* Counting sort buffer - will be allocated after we know approximate dict_size */
    /* For now, we use a simpler approach: collect indices, sort, then deduplicate */
    /* We'll use the indices-based approach with qsort for now, and optimize further if needed */

    for (int si = 0; si < sentence_count; si++) {
        Sentence *sent = &sentences[si];
        const char *orig = sent->orig;
        int len = sent->orig_len;

        /* Tokenize: use original text for proper casing detection */
        int word_count = 0;
        int idx_count = 0;
        int i = 0;

        while (i < len) {
            unsigned char c = orig[i];
            if (c == '\0' || (char_flags[c] & CF_SEP)) { i++; continue; }
            /* Start of a word */
            int start = i;
            while (i < len && orig[i] != '\0' && !(char_flags[(unsigned char)orig[i]] & CF_SEP)) i++;
            int wlen = i - start;
            if (wlen <= 0) continue;

            int blen = wlen < 255 ? wlen : 255;
            /* Lowercase */
            for (int j = 0; j < blen; j++) {
                unsigned char ch = orig[start + j];
                lower_buf[j] = (ch >= 'A' && ch <= 'Z') ? ch + 32 : ch;
            }
            lower_buf[blen] = '\0';

            /* Check stopword */
            unsigned int h = djb2_hash_n(lower_buf, blen);
            if (is_stopword_n(lower_buf, blen, h)) continue;

            /* Count vowels for structural vector */
            int vowels = 0;
            for (int j = 0; j < blen; j++) {
                if (char_flags[(unsigned char)lower_buf[j]] & CF_VOWEL) vowels++;
            }

            /* Store word info for structural vector */
            if (word_count >= ti_cap) {
                /* This shouldn't happen with reasonable input, but handle gracefully */
                ti_cap *= 2;
                int *new_wl = (int *)arena_alloc(ti_cap * sizeof(int));
                int *new_vc = (int *)arena_alloc(ti_cap * sizeof(int));
                memcpy(new_wl, ti_word_lengths, word_count * sizeof(int));
                memcpy(new_vc, ti_vowel_counts, word_count * sizeof(int));
                ti_word_lengths = new_wl;
                ti_vowel_counts = new_vc;
            }
            ti_word_lengths[word_count] = blen;
            ti_vowel_counts[word_count] = vowels;
            word_count++;

            /* Insert into dictionary */
            int dict_idx = dict_insert(lower_buf, blen, h);

            /* Store dict index */
            if (idx_count >= tmp_cap) {
                tmp_cap *= 2;
                int *new_tmp = (int *)arena_alloc(tmp_cap * sizeof(int));
                memcpy(new_tmp, tmp_indices, idx_count * sizeof(int));
                tmp_indices = new_tmp;
            }
            tmp_indices[idx_count++] = dict_idx;
        }

        /* ---- Build sparse TF vector from tmp_indices[0..idx_count-1] ---- */
        if (idx_count == 0) {
            sent->semantic.indices = NULL;
            sent->semantic.tf = NULL;
            sent->semantic.nnz = 0;
            sent->semantic.norm = 0.0f;
        } else {
            /* Sort indices */
            /* Use insertion sort for small arrays, qsort for larger */
            if (idx_count <= 32) {
                /* Insertion sort */
                for (int a = 1; a < idx_count; a++) {
                    int key = tmp_indices[a];
                    int b = a - 1;
                    while (b >= 0 && tmp_indices[b] > key) {
                        tmp_indices[b + 1] = tmp_indices[b];
                        b--;
                    }
                    tmp_indices[b + 1] = key;
                }
            } else {
                /* For larger arrays, use a simple radix/counting approach if dict_size is small,
                   otherwise fall back to qsort */
                /* qsort is actually fine here since this only runs during preprocessing */
                extern int int_cmp(const void *, const void *);
                qsort(tmp_indices, idx_count, sizeof(int), int_cmp);
            }

            /* Count unique entries */
            int nnz = 1;
            for (int a = 1; a < idx_count; a++) {
                if (tmp_indices[a] != tmp_indices[a - 1]) nnz++;
            }

            /* Allocate sparse vector in arena */
            int *sv_indices = (int *)arena_alloc(nnz * sizeof(int));
            unsigned short *sv_tf = (unsigned short *)arena_alloc(nnz * sizeof(unsigned short));

            /* Fill */
            int k = 0;
            int a = 0;
            while (a < idx_count) {
                int cur = tmp_indices[a];
                int tf = 0;
                while (a < idx_count && tmp_indices[a] == cur) { tf++; a++; }
                sv_indices[k] = cur;
                sv_tf[k] = (unsigned short)tf;
                k++;
            }

            /* Compute L2 norm = sqrt(sum(tf^2)) */
            float norm_sq = 0.0f;
            for (int j = 0; j < nnz; j++) {
                float t = (float)sv_tf[j];
                norm_sq += t * t;
            }

            sent->semantic.indices = sv_indices;
            sent->semantic.tf = sv_tf;
            sent->semantic.nnz = nnz;
            sent->semantic.norm = sqrtf(norm_sq);
        }

        /* ---- Compute structural vector ---- */
        TokenInfo ti;
        ti.word_count = word_count;
        ti.word_lengths = ti_word_lengths;
        ti.vowel_counts = ti_vowel_counts;

        double tmp_struct[7];
        compute_structural_vector(&ti, orig, len, tmp_struct);
        minmax_normalize(tmp_struct, sent->struct_norm);
    }

    /* ---- Process query ---- */
    /* Tokenize query */
    int q_word_count = 0;
    int q_idx_count = 0;
    /* Reuse tmp_indices for query */
    {
        const char *text = query;
        int len = qlen;
        int i = 0;
        while (i < len) {
            unsigned char c = text[i];
            if (char_flags[c] & CF_SEP) { i++; continue; }
            int start = i;
            while (i < len && !(char_flags[(unsigned char)text[i]] & CF_SEP)) i++;
            int wlen = i - start;
            if (wlen <= 0) continue;

            int blen = wlen < 255 ? wlen : 255;
            for (int j = 0; j < blen; j++) {
                unsigned char ch = text[start + j];
                lower_buf[j] = (ch >= 'A' && ch <= 'Z') ? ch + 32 : ch;
            }
            lower_buf[blen] = '\0';

            unsigned int h = djb2_hash_n(lower_buf, blen);
            if (is_stopword_n(lower_buf, blen, h)) continue;

            /* Count vowels */
            int vowels = 0;
            for (int j = 0; j < blen; j++) {
                if (char_flags[(unsigned char)lower_buf[j]] & CF_VOWEL) vowels++;
            }

            if (q_word_count >= ti_cap) {
                ti_cap *= 2;
                int *new_wl = (int *)arena_alloc(ti_cap * sizeof(int));
                int *new_vc = (int *)arena_alloc(ti_cap * sizeof(int));
                memcpy(new_wl, ti_word_lengths, q_word_count * sizeof(int));
                memcpy(new_vc, ti_vowel_counts, q_word_count * sizeof(int));
                ti_word_lengths = new_wl;
                ti_vowel_counts = new_vc;
            }
            ti_word_lengths[q_word_count] = blen;
            ti_vowel_counts[q_word_count] = vowels;
            q_word_count++;

            /* Lookup in dictionary (do NOT insert) */
            int dict_idx = dict_lookup(lower_buf, blen, h);
            if (dict_idx >= 0) {
                if (q_idx_count >= tmp_cap) {
                    tmp_cap *= 2;
                    int *new_tmp = (int *)arena_alloc(tmp_cap * sizeof(int));
                    memcpy(new_tmp, tmp_indices, q_idx_count * sizeof(int));
                    tmp_indices = new_tmp;
                }
                tmp_indices[q_idx_count++] = dict_idx;
            }
        }
    }

    /* Build query sparse vector (normalized - since we compute dot/s_norm for sentences) */
    int *q_indices = NULL;
    double *q_values = NULL; /* normalized TF values for query */
    int q_nnz = 0;

    if (q_idx_count > 0) {
        /* Sort */
        if (q_idx_count <= 32) {
            for (int a = 1; a < q_idx_count; a++) {
                int key = tmp_indices[a];
                int b = a - 1;
                while (b >= 0 && tmp_indices[b] > key) {
                    tmp_indices[b + 1] = tmp_indices[b];
                    b--;
                }
                tmp_indices[b + 1] = key;
            }
        } else {
            extern int int_cmp(const void *, const void *);
            qsort(tmp_indices, q_idx_count, sizeof(int), int_cmp);
        }

        /* Count unique */
        int nnz = 1;
        for (int a = 1; a < q_idx_count; a++) {
            if (tmp_indices[a] != tmp_indices[a - 1]) nnz++;
        }

        q_indices = (int *)arena_alloc(nnz * sizeof(int));
        q_values = (double *)arena_alloc(nnz * sizeof(double));

        int k = 0, a = 0;
        while (a < q_idx_count) {
            int cur = tmp_indices[a];
            int tf = 0;
            while (a < q_idx_count && tmp_indices[a] == cur) { tf++; a++; }
            q_indices[k] = cur;
            q_values[k] = (double)tf;
            k++;
        }
        q_nnz = nnz;

        /* L2 normalize query vector */
        double norm_sq = 0;
        for (int j = 0; j < q_nnz; j++) norm_sq += q_values[j] * q_values[j];
        double norm = sqrt(norm_sq);
        if (norm > 0) {
            double inv_norm = 1.0 / norm;
            for (int j = 0; j < q_nnz; j++) q_values[j] *= inv_norm;
        }
    }

    /* Query structural vector */
    TokenInfo q_ti;
    q_ti.word_count = q_word_count;
    q_ti.word_lengths = ti_word_lengths;
    q_ti.vowel_counts = ti_vowel_counts;

    double q_struct[7], q_struct_norm[7];
    compute_structural_vector(&q_ti, query, qlen, q_struct);
    minmax_normalize(q_struct, q_struct_norm);

    /* ---- Scoring with min-heap ---- */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) { flush_out(); return 0; }

    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    double one_minus_alpha = 1.0 - alpha;

    for (int i = 0; i < sentence_count; i++) {
        const SparseTFVec *sv = &sentences[i].semantic;

        /* Compute semantic similarity:
         * cosine(q, s) = dot(q_normalized, s_raw) / s_norm
         * where q_values are already L2-normalized,
         * and s has raw TF values with precomputed norm */
        double s_sem = 0.0;
        if (q_nnz > 0 && sv->nnz > 0 && sv->norm > 0.0f) {
            /* Sparse dot product between q (normalized double) and s (raw uint16_t TF) */
            const int * restrict qi = q_indices;
            const double * restrict qv = q_values;
            const int * restrict si_arr = sv->indices;
            const unsigned short * restrict stf = sv->tf;
            int qn = q_nnz, sn = sv->nnz;
            double dot = 0.0;
            int qi_pos = 0, si_pos = 0;
            while (qi_pos < qn && si_pos < sn) {
                int qidx = qi[qi_pos];
                int sidx = si_arr[si_pos];
                if (qidx == sidx) {
                    dot += qv[qi_pos] * (double)stf[si_pos];
                    qi_pos++; si_pos++;
                } else if (qidx < sidx) {
                    qi_pos++;
                } else {
                    si_pos++;
                }
            }
            s_sem = dot / (double)sv->norm;
        }

        /* Early skip: if semantic similarity is 0, check if structural alone can beat heap min */
        double score;
        if (s_sem == 0.0 && heap_size >= K) {
            /* Maximum possible structural cosine is 1.0 */
            double max_possible = one_minus_alpha * 1.0;
            if (max_possible < heap[0].score) continue;
            if (max_possible == heap[0].score && i >= heap[0].index) continue;
        }

        double s_struct = cosine_similarity_7(q_struct_norm, sentences[i].struct_norm);
        score = alpha * s_sem + one_minus_alpha * s_struct;

        if (heap_size < K) {
            heap[heap_size].index = i;
            heap[heap_size].score = score;
            heap_size++;
            heap_sift_up(heap, heap_size - 1);
        } else if (score > heap[0].score || (score == heap[0].score && i < heap[0].index)) {
            heap[0].index = i;
            heap[0].score = score;
            heap_sift_down(heap, heap_size, 0);
        }
    }

    /* Sort K results */
    qsort(heap, heap_size, sizeof(ScoreEntry), score_compare);

    /* Output using original text */
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = sentences[idx].orig;
        int slen = sentences[idx].orig_len;
        /* Skip leading whitespace */
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        /* Find actual end (exclude trailing null from delimiter replacement) */
        int end = slen;
        while (end > start && s[end - 1] == '\0') end--;
        if (end > start) {
            out_str(s + start, end - start);
        }
    }
    flush_out();

    /* No cleanup - let OS reclaim all memory */
    return 0;
}

/* Comparison function for qsort of int arrays */
int int_cmp(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}
