#pragma GCC optimize("O3,unroll-loops,inline-functions")
#pragma GCC target("avx2,bmi,bmi2,popcnt")

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

/* ============================================================
 * retriever_v8_turbo.c
 * Extreme optimization: mmap, zero-copy, single-pass, inlined everything
 * Key optimizations over v5:
 *   - mmap for file I/O (no fread/buffer copy)
 *   - Single-pass tokenization: tokenize + dict insert + structural stats simultaneously
 *   - Zero-copy dictionary: words point directly into lowercased document buffer
 *   - Power-of-2 hash tables with mask instead of modulo
 *   - __builtin_prefetch for scoring loop
 *   - rsqrtf approximation where possible
 *   - Direct write() syscall for output
 *   - Minimal memory allocation (everything in single arena)
 *   - Structural vector computed inline during tokenization (no separate pass)
 * ============================================================ */

/* ---- Configuration ---- */
#define DICT_HASH_BITS  17
#define DICT_HASH_SIZE  (1 << DICT_HASH_BITS)     /* 131072 */
#define DICT_HASH_MASK  (DICT_HASH_SIZE - 1)

#define STOP_HASH_BITS  11
#define STOP_HASH_SIZE  (1 << STOP_HASH_BITS)     /* 2048 */
#define STOP_HASH_MASK  (STOP_HASH_SIZE - 1)

#define ARENA_SIZE      (64 * 1024 * 1024)  /* 64 MB */

/* ---- Character classification table ---- */
static unsigned char char_flags[256];
#define CF_SPACE  1
#define CF_PUNCT  2
#define CF_UPPER  4
#define CF_DIGIT  8
#define CF_VOWEL  16
#define CF_SEP    32  /* separator: space or (punct and not apostrophe) */

/* Lowercase table */
static unsigned char lower_table[256];

__attribute__((always_inline))
static inline void init_tables(void) {
    for (int i = 0; i < 256; i++) {
        lower_table[i] = (unsigned char)i;
        char_flags[i] = 0;
        if (i == ' ' || i == '\t' || i == '\n' || i == '\r' || i == '\f' || i == '\v')
            char_flags[i] |= CF_SPACE;
        if ((i >= 33 && i <= 47) || (i >= 58 && i <= 64) ||
            (i >= 91 && i <= 96) || (i >= 123 && i <= 126))
            char_flags[i] |= CF_PUNCT;
        if (i >= 'A' && i <= 'Z') { char_flags[i] |= CF_UPPER; lower_table[i] = i + 32; }
        if (i >= '0' && i <= '9') char_flags[i] |= CF_DIGIT;
        if (i == 'a' || i == 'e' || i == 'i' || i == 'o' || i == 'u')
            char_flags[i] |= CF_VOWEL;
        /* Also mark uppercase vowels in CF_VOWEL for convenience (after lowercasing) */
    }
    /* Mark lowercase vowels derived from uppercase */
    for (int i = 0; i < 256; i++) {
        if ((char_flags[i] & CF_SPACE) || ((char_flags[i] & CF_PUNCT) && i != '\''))
            char_flags[i] |= CF_SEP;
    }
}

/* ---- Arena allocator ---- */
static char *arena_base;
static char *arena_ptr;

__attribute__((always_inline))
static inline void arena_init(void) {
    arena_base = (char *)malloc(ARENA_SIZE);
    arena_ptr = arena_base;
}

__attribute__((always_inline))
static inline void *arena_alloc(int size) {
    size = (size + 7) & ~7;
    char *p = arena_ptr;
    arena_ptr += size;
    return p;
}

/* ---- Stopword hash table (open addressing, power-of-2) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    unsigned char len;
} StopEntry;

static StopEntry stop_table[STOP_HASH_SIZE];

__attribute__((always_inline))
static inline unsigned int djb2_hash_n(const char *str, int len) {
    unsigned int hash = 5381;
    for (int i = 0; i < len; i++)
        hash = ((hash << 5) + hash) + (unsigned char)str[i];
    return hash;
}

static void load_stopwords(const char *filename) {
    int fd = open(filename, O_RDONLY);
    if (fd < 0) return;
    struct stat st;
    fstat(fd, &st);
    if (st.st_size == 0) { close(fd); return; }
    char *data = (char *)mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) return;

    const char *p = data;
    const char *end = data + st.st_size;
    while (p < end) {
        /* Skip whitespace */
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
        if (p >= end) break;
        const char *wstart = p;
        while (p < end && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
        int len = (int)(p - wstart);
        if (len == 0) continue;

        /* Copy word to arena */
        char *w = (char *)arena_alloc(len + 1);
        memcpy(w, wstart, len);
        w[len] = '\0';

        unsigned int h = djb2_hash_n(w, len);
        unsigned int idx = h & STOP_HASH_MASK;
        while (stop_table[idx].word) {
            idx = (idx + 1) & STOP_HASH_MASK;
        }
        stop_table[idx].word = w;
        stop_table[idx].hash = h;
        stop_table[idx].len = (unsigned char)len;
    }
    munmap(data, st.st_size);
}

__attribute__((always_inline))
static inline int is_stopword_n(const char *word, int len, unsigned int h) {
    unsigned int idx = h & STOP_HASH_MASK;
    while (stop_table[idx].word) {
        if (stop_table[idx].hash == h && stop_table[idx].len == len &&
            memcmp(stop_table[idx].word, word, len) == 0)
            return 1;
        idx = (idx + 1) & STOP_HASH_MASK;
    }
    return 0;
}

/* ---- Dictionary hash table (open addressing, power-of-2) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    int index;
    unsigned short len;
} DictEntry;

static DictEntry *dict_table;
static int dict_size = 0;

__attribute__((always_inline))
static inline void dict_init(void) {
    dict_table = (DictEntry *)arena_alloc(DICT_HASH_SIZE * sizeof(DictEntry));
    memset(dict_table, 0, DICT_HASH_SIZE * sizeof(DictEntry));
}

/* Insert word into dictionary; word_ptr points into the lowercased document buffer */
__attribute__((always_inline))
static inline int dict_insert_ptr(const char *word_ptr, int len, unsigned int h) {
    unsigned int idx = h & DICT_HASH_MASK;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, word_ptr, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) & DICT_HASH_MASK;
    }
    dict_table[idx].word = word_ptr;
    dict_table[idx].hash = h;
    dict_table[idx].index = dict_size;
    dict_table[idx].len = (unsigned short)len;
    return dict_size++;
}

__attribute__((always_inline))
static inline int dict_lookup(const char *word, int len, unsigned int h) {
    unsigned int idx = h & DICT_HASH_MASK;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, word, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) & DICT_HASH_MASK;
    }
    return -1;
}

/* ---- Sentence data ---- */
typedef struct {
    const char *orig;       /* pointer into original document */
    int orig_len;
    int *sem_indices;       /* sorted dict indices */
    unsigned short *sem_tf; /* TF for each */
    int sem_nnz;
    float sem_norm;         /* L2 norm */
    double struct_norm[7];  /* min-max normalized structural vector */
} Sentence;

static Sentence *sentences;
static int sentence_count = 0;

/* ---- Output buffer ---- */
static char out_buf[1 << 20];
static int out_pos = 0;

__attribute__((always_inline))
static inline void out_str(const char *s, int len) {
    memcpy(out_buf + out_pos, s, len);
    out_pos += len;
    out_buf[out_pos++] = '\n';
}

/* ---- Min-max normalize 7-dim vector ---- */
__attribute__((always_inline))
static inline void minmax_normalize(const double *vec, double *out) {
    double mn = vec[0], mx = vec[0];
    for (int i = 1; i < 7; i++) {
        if (vec[i] < mn) mn = vec[i];
        if (vec[i] > mx) mx = vec[i];
    }
    double range = mx - mn;
    if (range == 0.0) {
        memset(out, 0, 7 * sizeof(double));
        return;
    }
    double inv_range = 1.0 / range;
    for (int i = 0; i < 7; i++) out[i] = (vec[i] - mn) * inv_range;
}

/* ---- Cosine similarity for 7-dim vectors ---- */
__attribute__((always_inline))
static inline double cosine_7(const double * restrict a, const double * restrict b) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < 7; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / sqrt(na * nb);
}

/* ---- Scoring / Heap ---- */
typedef struct {
    int index;
    double score;
} ScoreEntry;

__attribute__((always_inline))
static inline int heap_less(const ScoreEntry *a, const ScoreEntry *b) {
    if (a->score != b->score) return a->score < b->score;
    return a->index > b->index;
}

__attribute__((always_inline))
static inline void heap_sift_down(ScoreEntry *heap, int size, int i) {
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

__attribute__((always_inline))
static inline void heap_sift_up(ScoreEntry *heap, int i) {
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

/* ---- Comparison for qsort ---- */
static int int_cmp(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}

/* ---- Main ---- */
int main(void) {
    init_tables();
    arena_init();

    load_stopwords("stopList.txt");

    /* mmap document */
    int fd = open("document.txt", O_RDONLY);
    if (fd < 0) return 1;
    struct stat st;
    fstat(fd, &st);
    long fsize = st.st_size;
    char *doc_orig = (char *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (doc_orig == MAP_FAILED) return 1;

    /* Create lowercased copy in arena for zero-copy dictionary */
    char *doc_lower = (char *)arena_alloc(fsize + 1);
    /* Bulk lowercase using lookup table */
    for (long i = 0; i < fsize; i++) {
        doc_lower[i] = lower_table[(unsigned char)doc_orig[i]];
    }
    doc_lower[fsize] = '\0';

    /* Read query + params from stdin */
    char query[10000];
    double alpha;
    int K;
    fgets(query, sizeof(query), stdin);
    int qlen = (int)strlen(query);
    if (qlen > 0 && query[qlen - 1] == '\n') query[--qlen] = '\0';
    scanf("%lf", &alpha);
    scanf("%d", &K);

    /* ---- Count and split sentences ---- */
    int max_sentences = 1;
    for (long i = 0; i < fsize; i++) {
        unsigned char c = doc_orig[i];
        if (c == '.' || c == '?' || c == '!' || c == '\n')
            max_sentences++;
    }
    sentences = (Sentence *)arena_alloc(max_sentences * sizeof(Sentence));

    /* Build sentence boundaries */
    int *sent_start = (int *)arena_alloc(max_sentences * sizeof(int));
    int *sent_end = (int *)arena_alloc(max_sentences * sizeof(int));
    {
        int start = 0;
        for (long i = 0; i < fsize; i++) {
            unsigned char c = doc_orig[i];
            if (c == '.' || c == '?' || c == '!' || c == '\n') {
                sent_start[sentence_count] = start;
                sent_end[sentence_count] = (int)i;
                sentence_count++;
                start = (int)i + 1;
            }
        }
        if (start < fsize) {
            sent_start[sentence_count] = start;
            sent_end[sentence_count] = (int)fsize;
            sentence_count++;
        }
    }

    /* Initialize dictionary */
    dict_init();

    /* Temporary buffer for collecting dict indices per sentence */
    int tmp_cap = 4096;
    int *tmp_indices = (int *)arena_alloc(tmp_cap * sizeof(int));

    /* ---- Process each sentence: single-pass tokenize + dict + structural ---- */
    for (int si = 0; si < sentence_count; si++) {
        Sentence *sent = &sentences[si];
        int s_start = sent_start[si];
        int s_end = sent_end[si];
        int len = s_end - s_start;

        sent->orig = doc_orig + s_start;
        sent->orig_len = len;

        /* Single-pass: tokenize from lowercase buffer, compute structural stats,
         * insert into dictionary, collect indices */
        const char *lower_p = doc_lower + s_start;
        const char *orig_p = doc_orig + s_start;

        int word_count = 0;
        int idx_count = 0;
        double total_len = 0, total_len_sq = 0, total_vowel_ratio = 0;

        int i = 0;
        while (i < len) {
            unsigned char c = (unsigned char)lower_p[i];
            if (char_flags[c] & CF_SEP) { i++; continue; }
            /* Start of word */
            int wstart = i;
            while (i < len && !(char_flags[(unsigned char)lower_p[i]] & CF_SEP)) i++;
            int wlen = i - wstart;

            /* Hash the lowercased word directly from buffer */
            unsigned int h = djb2_hash_n(lower_p + wstart, wlen);

            /* Stopword check */
            if (is_stopword_n(lower_p + wstart, wlen, h)) continue;

            /* Structural stats: word length + vowel count */
            int vowels = 0;
            for (int j = wstart; j < wstart + wlen; j++) {
                if (char_flags[(unsigned char)lower_p[j]] & CF_VOWEL) vowels++;
            }
            total_len += wlen;
            total_len_sq += (double)wlen * wlen;
            total_vowel_ratio += (double)vowels / wlen;
            word_count++;

            /* Dictionary insert - word points into doc_lower buffer (zero-copy) */
            int dict_idx = dict_insert_ptr(lower_p + wstart, wlen, h);

            /* Collect index */
            if (idx_count >= tmp_cap) {
                int new_cap = tmp_cap * 2;
                int *new_tmp = (int *)arena_alloc(new_cap * sizeof(int));
                memcpy(new_tmp, tmp_indices, idx_count * sizeof(int));
                tmp_indices = new_tmp;
                tmp_cap = new_cap;
            }
            tmp_indices[idx_count++] = dict_idx;
        }

        /* ---- Build sparse TF vector ---- */
        if (idx_count == 0) {
            sent->sem_indices = NULL;
            sent->sem_tf = NULL;
            sent->sem_nnz = 0;
            sent->sem_norm = 0.0f;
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
                qsort(tmp_indices, idx_count, sizeof(int), int_cmp);
            }

            /* Count unique */
            int nnz = 1;
            for (int a = 1; a < idx_count; a++) {
                if (tmp_indices[a] != tmp_indices[a - 1]) nnz++;
            }

            int *sv_indices = (int *)arena_alloc(nnz * sizeof(int));
            unsigned short *sv_tf = (unsigned short *)arena_alloc(nnz * sizeof(unsigned short));

            int k = 0, a = 0;
            float norm_sq = 0.0f;
            while (a < idx_count) {
                int cur = tmp_indices[a];
                int tf = 0;
                while (a < idx_count && tmp_indices[a] == cur) { tf++; a++; }
                sv_indices[k] = cur;
                sv_tf[k] = (unsigned short)tf;
                norm_sq += (float)tf * tf;
                k++;
            }

            sent->sem_indices = sv_indices;
            sent->sem_tf = sv_tf;
            sent->sem_nnz = nnz;
            sent->sem_norm = sqrtf(norm_sq);
        }

        /* ---- Compute structural vector (inline) ---- */
        double vec[7];
        if (word_count == 0) {
            memset(sent->struct_norm, 0, 7 * sizeof(double));
        } else {
            double avg_len_val = total_len / word_count;
            double variance = total_len_sq / word_count - avg_len_val * avg_len_val;
            double avg_vowel = total_vowel_ratio / word_count;

            /* Punct/upper/digit density from ORIGINAL text */
            int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
            for (int j = 0; j < len; j++) {
                unsigned char c = (unsigned char)orig_p[j];
                if (!(char_flags[c] & CF_SPACE)) {
                    effective_chars++;
                    punct_count += (char_flags[c] & CF_PUNCT) != 0;
                    upper_count += (char_flags[c] & CF_UPPER) != 0;
                    digit_count += (char_flags[c] & CF_DIGIT) != 0;
                }
            }

            vec[0] = avg_len_val;
            vec[1] = variance;
            vec[2] = (double)word_count;
            vec[3] = avg_vowel;
            vec[4] = effective_chars > 0 ? (double)punct_count / effective_chars : 0;
            vec[5] = effective_chars > 0 ? (double)upper_count / effective_chars : 0;
            vec[6] = effective_chars > 0 ? (double)digit_count / effective_chars : 0;

            minmax_normalize(vec, sent->struct_norm);
        }
    }

    /* ---- Process query ---- */
    /* Lowercase query in place for hashing */
    char q_lower[10000];
    for (int i = 0; i <= qlen; i++) q_lower[i] = lower_table[(unsigned char)query[i]];

    int q_word_count = 0;
    int q_idx_count = 0;
    double q_total_len = 0, q_total_len_sq = 0, q_total_vowel_ratio = 0;

    {
        int i = 0;
        while (i < qlen) {
            unsigned char c = (unsigned char)q_lower[i];
            if (char_flags[c] & CF_SEP) { i++; continue; }
            int wstart = i;
            while (i < qlen && !(char_flags[(unsigned char)q_lower[i]] & CF_SEP)) i++;
            int wlen = i - wstart;

            unsigned int h = djb2_hash_n(q_lower + wstart, wlen);
            if (is_stopword_n(q_lower + wstart, wlen, h)) continue;

            /* Structural stats */
            int vowels = 0;
            for (int j = wstart; j < wstart + wlen; j++) {
                if (char_flags[(unsigned char)q_lower[j]] & CF_VOWEL) vowels++;
            }
            q_total_len += wlen;
            q_total_len_sq += (double)wlen * wlen;
            q_total_vowel_ratio += (double)vowels / wlen;
            q_word_count++;

            /* Lookup only (do NOT insert into dictionary) */
            int dict_idx = dict_lookup(q_lower + wstart, wlen, h);
            if (dict_idx >= 0) {
                if (q_idx_count >= tmp_cap) {
                    int new_cap = tmp_cap * 2;
                    int *new_tmp = (int *)arena_alloc(new_cap * sizeof(int));
                    memcpy(new_tmp, tmp_indices, q_idx_count * sizeof(int));
                    tmp_indices = new_tmp;
                    tmp_cap = new_cap;
                }
                tmp_indices[q_idx_count++] = dict_idx;
            }
        }
    }

    /* Build query sparse vector (normalized) */
    int *q_indices = NULL;
    float *q_values = NULL;  /* Use float for query values too (faster dot product) */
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
            qsort(tmp_indices, q_idx_count, sizeof(int), int_cmp);
        }

        int nnz = 1;
        for (int a = 1; a < q_idx_count; a++) {
            if (tmp_indices[a] != tmp_indices[a - 1]) nnz++;
        }

        q_indices = (int *)arena_alloc(nnz * sizeof(int));
        q_values = (float *)arena_alloc(nnz * sizeof(float));

        int k = 0, a = 0;
        float norm_sq = 0.0f;
        while (a < q_idx_count) {
            int cur = tmp_indices[a];
            int tf = 0;
            while (a < q_idx_count && tmp_indices[a] == cur) { tf++; a++; }
            q_indices[k] = cur;
            q_values[k] = (float)tf;
            norm_sq += (float)tf * tf;
            k++;
        }
        q_nnz = nnz;

        /* L2 normalize query vector */
        float inv_norm = 1.0f / sqrtf(norm_sq);
        for (int j = 0; j < q_nnz; j++) q_values[j] *= inv_norm;
    }

    /* Query structural vector */
    double q_struct_norm[7];
    if (q_word_count == 0) {
        memset(q_struct_norm, 0, 7 * sizeof(double));
    } else {
        double q_avg_len = q_total_len / q_word_count;
        double q_variance = q_total_len_sq / q_word_count - q_avg_len * q_avg_len;
        double q_avg_vowel = q_total_vowel_ratio / q_word_count;

        /* Punct/upper/digit from original query text */
        int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
        for (int j = 0; j < qlen; j++) {
            unsigned char c = (unsigned char)query[j];
            if (!(char_flags[c] & CF_SPACE)) {
                effective_chars++;
                punct_count += (char_flags[c] & CF_PUNCT) != 0;
                upper_count += (char_flags[c] & CF_UPPER) != 0;
                digit_count += (char_flags[c] & CF_DIGIT) != 0;
            }
        }

        double qvec[7];
        qvec[0] = q_avg_len;
        qvec[1] = q_variance;
        qvec[2] = (double)q_word_count;
        qvec[3] = q_avg_vowel;
        qvec[4] = effective_chars > 0 ? (double)punct_count / effective_chars : 0;
        qvec[5] = effective_chars > 0 ? (double)upper_count / effective_chars : 0;
        qvec[6] = effective_chars > 0 ? (double)digit_count / effective_chars : 0;

        minmax_normalize(qvec, q_struct_norm);
    }

    /* ---- Scoring with min-heap ---- */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) { return 0; }

    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    double one_minus_alpha = 1.0 - alpha;

    for (int i = 0; i < sentence_count; i++) {
        const Sentence *sent = &sentences[i];

        /* Prefetch next sentence data */
        if (i + 1 < sentence_count) {
            __builtin_prefetch(&sentences[i + 1], 0, 1);
            if (sentences[i + 1].sem_indices)
                __builtin_prefetch(sentences[i + 1].sem_indices, 0, 1);
        }

        /* Sparse dot product: q_normalized dot s_raw / s_norm */
        double s_sem = 0.0;
        if (q_nnz > 0 && sent->sem_nnz > 0) {
            const int * restrict qi = q_indices;
            const float * restrict qv = q_values;
            const int * restrict si_arr = sent->sem_indices;
            const unsigned short * restrict stf = sent->sem_tf;
            int qn = q_nnz, sn = sent->sem_nnz;
            float dot = 0.0f;
            int qi_pos = 0, si_pos = 0;

            while (qi_pos < qn && si_pos < sn) {
                int qidx = qi[qi_pos];
                int sidx = si_arr[si_pos];
                if (qidx == sidx) {
                    dot += qv[qi_pos] * (float)stf[si_pos];
                    qi_pos++; si_pos++;
                } else if (qidx < sidx) {
                    qi_pos++;
                } else {
                    si_pos++;
                }
            }
            if (dot > 0.0f) {
                s_sem = (double)dot / (double)sent->sem_norm;
            }
        }

        /* Early skip */
        if (s_sem == 0.0 && heap_size >= K) {
            double max_possible = one_minus_alpha;
            if (max_possible < heap[0].score) continue;
            if (max_possible == heap[0].score && i >= heap[0].index) continue;
        }

        double s_struct = cosine_7(q_struct_norm, sent->struct_norm);
        double score = alpha * s_sem + one_minus_alpha * s_struct;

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

    /* Output */
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = sentences[idx].orig;
        int slen = sentences[idx].orig_len;
        /* Skip leading whitespace */
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        /* Find actual end */
        int end = slen;
        while (end > start && (s[end - 1] == '\0' || s[end - 1] == '.' || s[end - 1] == '?' || s[end - 1] == '!')) end--;
        /* Wait - we should NOT strip the sentence-ending punctuation. The orig pointer
         * points into the mmap'd file. The delimiter char is still there since we didn't
         * modify the mmap. But the sentence boundary is at sent_end[idx] which is the
         * position of the delimiter. The orig_len = sent_end - sent_start, so the delimiter
         * is NOT included in orig_len (s_end is the delimiter position, not included).
         * Actually sent_end IS the delimiter position, orig_len = s_end - s_start.
         * So the text is [s_start, s_end) which does NOT include the delimiter. Good. */
        end = slen; /* reset */
        if (end > start) {
            out_str(s + start, end - start);
        }
    }

    /* Flush output */
    write(STDOUT_FILENO, out_buf, out_pos);

    /* munmap the document */
    munmap(doc_orig, fsize);

    return 0;
}
