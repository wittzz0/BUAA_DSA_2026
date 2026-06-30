#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ============================================================
 * retriever_v7_soa.c
 * Structure-of-Arrays + float32 + precomputed structural scores
 * + accumulator-based semantic scoring (inverted index approach)
 *
 * Key optimizations over v5:
 *   1. Float32 everywhere for similarity computations
 *   2. SOA layout for sparse vectors: one big index array + one big tf array
 *      with per-sentence offsets
 *   3. Inverted index: for each dict word, list of (sent_id, tf) pairs
 *      -> scoring loop iterates query words and accumulates into score[]
 *   4. Precompute structural cosine for ALL sentences before scoring loop
 *   5. Store inv_norm (1/norm) to avoid division in hot loop
 *   6. Minimal branching in scoring loop
 *   7. No qsort for final K results (selection sort for small K)
 * ============================================================ */

/* ---- Configuration ---- */
#define HASH_SIZE      131071   /* prime, for dictionary hash table */
#define STOP_HASH_SIZE 2039     /* prime, for stopword hash table */
#define ARENA_SIZE     (80 * 1024 * 1024)  /* 80 MB arena */

/* ---- Character classification table ---- */
static unsigned char char_flags[256];
#define CF_SPACE  1
#define CF_PUNCT  2
#define CF_UPPER  4
#define CF_DIGIT  8
#define CF_VOWEL  16
#define CF_SEP    32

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
    size = (size + 7) & ~7;
    char *p = arena_ptr;
    arena_ptr += size;
    return p;
}

/* ---- Stopword hash table (open addressing) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
} StopEntry;

static StopEntry stop_table[STOP_HASH_SIZE];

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
        int len = strlen(buf);
        unsigned int h = djb2_hash_n(buf, len);
        unsigned int idx = h % STOP_HASH_SIZE;
        while (stop_table[idx].word) {
            idx = (idx + 1) % STOP_HASH_SIZE;
        }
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

/* ---- Dictionary hash table (open addressing) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    int index;
} DictEntry;

static DictEntry *dict_table;
static int dict_size = 0;

static void dict_init(void) {
    dict_table = (DictEntry *)arena_alloc(HASH_SIZE * sizeof(DictEntry));
    memset(dict_table, 0, HASH_SIZE * sizeof(DictEntry));
}

static inline int dict_insert(const char *word, int len, unsigned int h) {
    unsigned int idx = h % HASH_SIZE;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h &&
            strncmp(dict_table[idx].word, word, len) == 0 &&
            dict_table[idx].word[len] == '\0')
            return dict_table[idx].index;
        idx = (idx + 1) % HASH_SIZE;
    }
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

/* ---- Inverted index structures ---- */
/* For each word in dictionary, store a list of (sentence_id, tf) pairs */
typedef struct {
    int *sent_ids;      /* sentence IDs containing this word */
    float *weighted_tf; /* tf * inv_norm for each sentence (precomputed) */
    int count;
    int capacity;
} PostingList;

/* ---- Sentence metadata ---- */
typedef struct {
    const char *orig;
    int orig_len;
} SentMeta;

/* ---- Structural vector (7-dim, min-max normalized) per sentence ---- */
/* Stored as SOA: 7 arrays of float, each of length sentence_count */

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

/* ---- Scoring ---- */
typedef struct {
    int index;
    float score;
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

    /* Keep original copy for structural vector */
    char *doc_orig = (char *)arena_alloc(fsize + 1);
    memcpy(doc_orig, doc, fsize + 1);

    /* Read query + params */
    char query[10000];
    float alpha;
    int K;
    fgets(query, sizeof(query), stdin);
    int qlen = strlen(query);
    if (qlen > 0 && query[qlen - 1] == '\n') query[--qlen] = '\0';
    {
        double tmp_alpha;
        scanf("%lf", &tmp_alpha);
        alpha = (float)tmp_alpha;
    }
    scanf("%d", &K);

    /* ---- Split sentences ---- */
    int max_sentences = 1;
    for (int i = 0; i < (int)fsize; i++) {
        if (doc[i] == '.' || doc[i] == '?' || doc[i] == '!' || doc[i] == '\n')
            max_sentences++;
    }

    SentMeta *sent_meta = (SentMeta *)arena_alloc(max_sentences * sizeof(SentMeta));
    int sentence_count = 0;

    {
        int start = 0;
        for (int i = 0; i < (int)fsize; i++) {
            if (doc[i] == '.' || doc[i] == '?' || doc[i] == '!' || doc[i] == '\n') {
                doc[i] = '\0';
                int len = i - start + 1;
                if (len > 0) {
                    sent_meta[sentence_count].orig = doc_orig + start;
                    sent_meta[sentence_count].orig_len = len;
                    sentence_count++;
                }
                start = i + 1;
            }
        }
        if (start < (int)fsize) {
            sent_meta[sentence_count].orig = doc_orig + start;
            sent_meta[sentence_count].orig_len = (int)fsize - start;
            sentence_count++;
        }
    }

    /* Initialize dictionary */
    dict_init();

    /* ---- Per-sentence data (SOA) ---- */
    /* Structural vectors: 7 float arrays */
    float *struct_vecs[7];
    for (int d = 0; d < 7; d++) {
        struct_vecs[d] = (float *)arena_alloc(sentence_count * sizeof(float));
    }
    /* inv_norm per sentence (1/L2_norm of TF vector) */
    float *sent_inv_norm = (float *)arena_alloc(sentence_count * sizeof(float));

    /* Temporary buffers */
    int tmp_cap = 4096;
    int *tmp_indices = (int *)arena_alloc(tmp_cap * sizeof(int));
    int ti_cap = 1024;
    int *ti_word_lengths = (int *)arena_alloc(ti_cap * sizeof(int));
    int *ti_vowel_counts = (int *)arena_alloc(ti_cap * sizeof(int));
    char lower_buf[256];

    /* ---- First pass: tokenize, build dictionary, compute structural vectors ---- */
    /* We also need to build sparse vectors but we'll store them temporarily
       to build the inverted index afterward. */

    /* Per-sentence sparse data: store as parallel arrays in arena */
    /* offsets[i] = start index in global_indices/global_tf for sentence i */
    int *sent_nnz = (int *)arena_alloc(sentence_count * sizeof(int));

    /* We'll collect all (sentence, dict_idx) pairs in a big array, then build inverted index */
    /* Actually, let's build per-sentence sparse vecs first, then construct inverted index */

    /* Temporary: for each sentence, store sorted (index, tf) pairs */
    /* We'll do two passes or store offsets. Let's use a big buffer approach. */
    /* Estimate total tokens: fsize/5 is a rough upper bound */
    int total_token_cap = (int)(fsize / 3) + 1024;
    int *global_indices = (int *)arena_alloc(total_token_cap * sizeof(int));
    unsigned short *global_tf = (unsigned short *)arena_alloc(total_token_cap * sizeof(unsigned short));
    int *sent_offset = (int *)arena_alloc((sentence_count + 1) * sizeof(int));
    int global_pos = 0;

    for (int si = 0; si < sentence_count; si++) {
        const char *orig = sent_meta[si].orig;
        int len = sent_meta[si].orig_len;

        int word_count = 0;
        int idx_count = 0;
        int i = 0;

        while (i < len) {
            unsigned char c = orig[i];
            if (c == '\0' || (char_flags[c] & CF_SEP)) { i++; continue; }
            int start = i;
            while (i < len && orig[i] != '\0' && !(char_flags[(unsigned char)orig[i]] & CF_SEP)) i++;
            int wlen = i - start;
            if (wlen <= 0) continue;

            int blen = wlen < 255 ? wlen : 255;
            for (int j = 0; j < blen; j++) {
                unsigned char ch = orig[start + j];
                lower_buf[j] = (ch >= 'A' && ch <= 'Z') ? ch + 32 : ch;
            }
            lower_buf[blen] = '\0';

            unsigned int h = djb2_hash_n(lower_buf, blen);
            if (is_stopword_n(lower_buf, blen, h)) continue;

            /* Vowel count */
            int vowels = 0;
            for (int j = 0; j < blen; j++) {
                if (char_flags[(unsigned char)lower_buf[j]] & CF_VOWEL) vowels++;
            }

            if (word_count >= ti_cap) {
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

            int dict_idx = dict_insert(lower_buf, blen, h);

            if (idx_count >= tmp_cap) {
                tmp_cap *= 2;
                int *new_tmp = (int *)arena_alloc(tmp_cap * sizeof(int));
                memcpy(new_tmp, tmp_indices, idx_count * sizeof(int));
                tmp_indices = new_tmp;
            }
            tmp_indices[idx_count++] = dict_idx;
        }

        /* Build sparse TF vector for this sentence */
        sent_offset[si] = global_pos;

        if (idx_count == 0) {
            sent_nnz[si] = 0;
            sent_inv_norm[si] = 0.0f;
        } else {
            /* Sort indices */
            if (idx_count <= 32) {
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
                extern int int_cmp(const void *, const void *);
                qsort(tmp_indices, idx_count, sizeof(int), int_cmp);
            }

            /* Deduplicate and compute TF */
            float norm_sq = 0.0f;
            int a = 0;
            while (a < idx_count) {
                int cur = tmp_indices[a];
                int tf = 0;
                while (a < idx_count && tmp_indices[a] == cur) { tf++; a++; }
                global_indices[global_pos] = cur;
                global_tf[global_pos] = (unsigned short)tf;
                norm_sq += (float)tf * (float)tf;
                global_pos++;
            }
            int nnz = global_pos - sent_offset[si];
            sent_nnz[si] = nnz;
            sent_inv_norm[si] = (norm_sq > 0.0f) ? 1.0f / sqrtf(norm_sq) : 0.0f;
        }

        /* Compute structural vector */
        if (word_count == 0) {
            for (int d = 0; d < 7; d++) struct_vecs[d][si] = 0.0f;
        } else {
            float total_len = 0.0f, total_len_sq = 0.0f, total_vowel_ratio = 0.0f;
            for (int j = 0; j < word_count; j++) {
                int wl = ti_word_lengths[j];
                total_len += wl;
                total_len_sq += (float)wl * wl;
                total_vowel_ratio += (float)ti_vowel_counts[j] / wl;
            }
            float avg_len = total_len / word_count;
            float variance = total_len_sq / word_count - avg_len * avg_len;
            float avg_vowel = total_vowel_ratio / word_count;

            int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
            for (int j = 0; j < len; j++) {
                unsigned char c = orig[j];
                if (c == '\0') continue;
                if (!(char_flags[c] & CF_SPACE)) {
                    effective_chars++;
                    if (char_flags[c] & CF_PUNCT) punct_count++;
                    if (char_flags[c] & CF_UPPER) upper_count++;
                    if (char_flags[c] & CF_DIGIT) digit_count++;
                }
            }

            float raw[7];
            raw[0] = avg_len;
            raw[1] = variance;
            raw[2] = (float)word_count;
            raw[3] = avg_vowel;
            raw[4] = effective_chars > 0 ? (float)punct_count / effective_chars : 0.0f;
            raw[5] = effective_chars > 0 ? (float)upper_count / effective_chars : 0.0f;
            raw[6] = effective_chars > 0 ? (float)digit_count / effective_chars : 0.0f;

            /* Min-max normalize */
            float mn = raw[0], mx = raw[0];
            for (int d = 1; d < 7; d++) {
                if (raw[d] < mn) mn = raw[d];
                if (raw[d] > mx) mx = raw[d];
            }
            float range = mx - mn;
            if (range == 0.0f) {
                for (int d = 0; d < 7; d++) struct_vecs[d][si] = 0.0f;
            } else {
                float inv_range = 1.0f / range;
                for (int d = 0; d < 7; d++) struct_vecs[d][si] = (raw[d] - mn) * inv_range;
            }
        }
    }
    sent_offset[sentence_count] = global_pos;

    /* ---- Build inverted index ---- */
    /* For each word in dictionary, collect list of (sent_id, weighted_tf) pairs
       where weighted_tf = tf * inv_norm */
    PostingList *postings = (PostingList *)arena_alloc(dict_size * sizeof(PostingList));
    memset(postings, 0, dict_size * sizeof(PostingList));

    /* First pass: count occurrences per word */
    int *word_doc_freq = (int *)arena_alloc(dict_size * sizeof(int));
    memset(word_doc_freq, 0, dict_size * sizeof(int));

    for (int si = 0; si < sentence_count; si++) {
        int off = sent_offset[si];
        int nnz = sent_nnz[si];
        for (int j = 0; j < nnz; j++) {
            word_doc_freq[global_indices[off + j]]++;
        }
    }

    /* Allocate posting lists */
    for (int w = 0; w < dict_size; w++) {
        int cnt = word_doc_freq[w];
        if (cnt > 0) {
            postings[w].sent_ids = (int *)arena_alloc(cnt * sizeof(int));
            postings[w].weighted_tf = (float *)arena_alloc(cnt * sizeof(float));
            postings[w].capacity = cnt;
            postings[w].count = 0;
        }
    }

    /* Second pass: fill posting lists */
    for (int si = 0; si < sentence_count; si++) {
        int off = sent_offset[si];
        int nnz = sent_nnz[si];
        float inv_n = sent_inv_norm[si];
        for (int j = 0; j < nnz; j++) {
            int widx = global_indices[off + j];
            float wtf = (float)global_tf[off + j] * inv_n;
            int pos = postings[widx].count;
            postings[widx].sent_ids[pos] = si;
            postings[widx].weighted_tf[pos] = wtf;
            postings[widx].count++;
        }
    }

    /* ---- Process query ---- */
    int q_word_count = 0;
    int q_idx_count = 0;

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

    /* Build query sparse vector (normalized) */
    int *q_indices = NULL;
    float *q_values = NULL;
    int q_nnz = 0;

    if (q_idx_count > 0) {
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

        int nnz = 1;
        for (int a = 1; a < q_idx_count; a++) {
            if (tmp_indices[a] != tmp_indices[a - 1]) nnz++;
        }

        q_indices = (int *)arena_alloc(nnz * sizeof(int));
        q_values = (float *)arena_alloc(nnz * sizeof(float));

        int k = 0, a = 0;
        while (a < q_idx_count) {
            int cur = tmp_indices[a];
            int tf = 0;
            while (a < q_idx_count && tmp_indices[a] == cur) { tf++; a++; }
            q_indices[k] = cur;
            q_values[k] = (float)tf;
            k++;
        }
        q_nnz = nnz;

        /* L2 normalize */
        float norm_sq = 0.0f;
        for (int j = 0; j < q_nnz; j++) norm_sq += q_values[j] * q_values[j];
        float norm = sqrtf(norm_sq);
        if (norm > 0.0f) {
            float inv_norm = 1.0f / norm;
            for (int j = 0; j < q_nnz; j++) q_values[j] *= inv_norm;
        }
    }

    /* Query structural vector */
    float q_struct_norm[7];
    if (q_word_count == 0) {
        memset(q_struct_norm, 0, sizeof(q_struct_norm));
    } else {
        float total_len = 0.0f, total_len_sq = 0.0f, total_vowel_ratio = 0.0f;
        for (int j = 0; j < q_word_count; j++) {
            int wl = ti_word_lengths[j];
            total_len += wl;
            total_len_sq += (float)wl * wl;
            total_vowel_ratio += (float)ti_vowel_counts[j] / wl;
        }
        float avg_len = total_len / q_word_count;
        float variance = total_len_sq / q_word_count - avg_len * avg_len;
        float avg_vowel = total_vowel_ratio / q_word_count;

        int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
        for (int j = 0; j < qlen; j++) {
            unsigned char c = query[j];
            if (c == '\0') continue;
            if (!(char_flags[c] & CF_SPACE)) {
                effective_chars++;
                if (char_flags[c] & CF_PUNCT) punct_count++;
                if (char_flags[c] & CF_UPPER) upper_count++;
                if (char_flags[c] & CF_DIGIT) digit_count++;
            }
        }

        float raw[7];
        raw[0] = avg_len;
        raw[1] = variance;
        raw[2] = (float)q_word_count;
        raw[3] = avg_vowel;
        raw[4] = effective_chars > 0 ? (float)punct_count / effective_chars : 0.0f;
        raw[5] = effective_chars > 0 ? (float)upper_count / effective_chars : 0.0f;
        raw[6] = effective_chars > 0 ? (float)digit_count / effective_chars : 0.0f;

        float mn = raw[0], mx = raw[0];
        for (int d = 1; d < 7; d++) {
            if (raw[d] < mn) mn = raw[d];
            if (raw[d] > mx) mx = raw[d];
        }
        float range = mx - mn;
        if (range == 0.0f) {
            memset(q_struct_norm, 0, sizeof(q_struct_norm));
        } else {
            float inv_range = 1.0f / range;
            for (int d = 0; d < 7; d++) q_struct_norm[d] = (raw[d] - mn) * inv_range;
        }
    }

    /* ---- Precompute structural cosine for ALL sentences ---- */
    float *struct_scores = (float *)arena_alloc(sentence_count * sizeof(float));

    /* Precompute query structural norm^2 */
    float q_s_norm_sq = 0.0f;
    for (int d = 0; d < 7; d++) q_s_norm_sq += q_struct_norm[d] * q_struct_norm[d];

    if (q_s_norm_sq == 0.0f) {
        /* Query structural vector is zero -> all structural scores are 0 */
        memset(struct_scores, 0, sentence_count * sizeof(float));
    } else {
        float q_s_norm = sqrtf(q_s_norm_sq);
        for (int si = 0; si < sentence_count; si++) {
            float dot = 0.0f, s_norm_sq = 0.0f;
            for (int d = 0; d < 7; d++) {
                float sv = struct_vecs[d][si];
                dot += q_struct_norm[d] * sv;
                s_norm_sq += sv * sv;
            }
            if (s_norm_sq == 0.0f) {
                struct_scores[si] = 0.0f;
            } else {
                struct_scores[si] = dot / (q_s_norm * sqrtf(s_norm_sq));
            }
        }
    }

    /* ---- Accumulator-based semantic scoring ---- */
    /* For each query word, walk posting list and accumulate dot products */
    float *sem_scores = (float *)arena_alloc(sentence_count * sizeof(float));
    memset(sem_scores, 0, sentence_count * sizeof(float));

    for (int qi = 0; qi < q_nnz; qi++) {
        int widx = q_indices[qi];
        float qval = q_values[qi]; /* normalized query TF for this word */
        PostingList *pl = &postings[widx];
        const int * restrict sids = pl->sent_ids;
        const float * restrict wtfs = pl->weighted_tf;
        int cnt = pl->count;
        for (int j = 0; j < cnt; j++) {
            sem_scores[sids[j]] += qval * wtfs[j];
        }
    }

    /* ---- Scoring with min-heap ---- */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) { flush_out(); return 0; }

    float one_minus_alpha = 1.0f - alpha;

    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    for (int i = 0; i < sentence_count; i++) {
        float score = alpha * sem_scores[i] + one_minus_alpha * struct_scores[i];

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

    /* Sort K results (K is small, use selection sort) */
    for (int i = 0; i < heap_size - 1; i++) {
        int best = i;
        for (int j = i + 1; j < heap_size; j++) {
            if (heap[j].score > heap[best].score ||
                (heap[j].score == heap[best].score && heap[j].index < heap[best].index)) {
                best = j;
            }
        }
        if (best != i) {
            ScoreEntry tmp = heap[i]; heap[i] = heap[best]; heap[best] = tmp;
        }
    }

    /* Output */
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = sent_meta[idx].orig;
        int slen = sent_meta[idx].orig_len;
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        int end = slen;
        while (end > start && s[end - 1] == '\0') end--;
        if (end > start) {
            out_str(s + start, end - start);
        }
    }
    flush_out();

    return 0;
}

/* Comparison function for qsort of int arrays */
int int_cmp(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}
