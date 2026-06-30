#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ===================== CONFIGURATION ===================== */
#define HASH_SIZE 100003
#define STOP_HASH_SIZE 1009
#define INITIAL_SENTENCES 256
#define INITIAL_DICT 512
#define STR_POOL_SIZE (1 << 20)  /* 1MB string pool */
#define ENTRY_POOL_SIZE 65536

/* ===================== CHARACTER TABLE ===================== */
static unsigned char char_flags[256];
#define CF_SPACE  1
#define CF_PUNCT  2
#define CF_UPPER  4
#define CF_DIGIT  8
#define CF_VOWEL  16
#define CF_SEP    32

static void init_char_flags(void) {
    memset(char_flags, 0, 256);
    for (int i = 0; i < 256; i++) {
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

/* ===================== STRING POOL ===================== */
static char *str_pool = NULL;
static int str_pool_used = 0;
static int str_pool_cap = 0;

static char *str_alloc(int len) {
    int need = len + 1;
    if (str_pool_used + need > str_pool_cap) {
        int newcap = str_pool_cap * 2;
        if (newcap < str_pool_used + need) newcap = str_pool_used + need + STR_POOL_SIZE;
        str_pool = realloc(str_pool, newcap);
        str_pool_cap = newcap;
    }
    char *p = str_pool + str_pool_used;
    str_pool_used += need;
    return p;
}

/* ===================== DICTIONARY HASH TABLE ===================== */
typedef struct HashEntry {
    char *word;
    int index;
    struct HashEntry *next;
} HashEntry;

static HashEntry *hash_table[HASH_SIZE];

/* Entry pool */
static HashEntry *entry_pool = NULL;
static int entry_pool_used = 0;
static int entry_pool_cap = 0;

static HashEntry *alloc_entry(void) {
    if (entry_pool_used >= entry_pool_cap) {
        entry_pool_cap = entry_pool_cap == 0 ? ENTRY_POOL_SIZE : entry_pool_cap * 2;
        entry_pool = realloc(entry_pool, entry_pool_cap * sizeof(HashEntry));
    }
    return &entry_pool[entry_pool_used++];
}

static char **dict_words = NULL;
static int dict_size = 0;
static int dict_cap = 0;

static inline unsigned int djb2_hash(const char *str) {
    unsigned int hash = 5381;
    while (*str)
        hash = ((hash << 5) + hash) + (unsigned char)*str++;
    return hash % HASH_SIZE;
}

static int dict_insert(const char *word, int wlen) {
    unsigned int h = djb2_hash(word);
    HashEntry *e = hash_table[h];
    while (e) {
        if (strcmp(e->word, word) == 0) return e->index;
        e = e->next;
    }
    if (dict_size >= dict_cap) {
        dict_cap = dict_cap == 0 ? INITIAL_DICT : dict_cap * 2;
        dict_words = realloc(dict_words, dict_cap * sizeof(char *));
    }
    char *w = str_alloc(wlen);
    memcpy(w, word, wlen + 1);
    dict_words[dict_size] = w;
    HashEntry *ne = alloc_entry();
    ne->word = w;
    ne->index = dict_size;
    ne->next = hash_table[h];
    hash_table[h] = ne;
    return dict_size++;
}

static int dict_lookup(const char *word) {
    unsigned int h = djb2_hash(word);
    HashEntry *e = hash_table[h];
    while (e) {
        if (strcmp(e->word, word) == 0) return e->index;
        e = e->next;
    }
    return -1;
}

/* ===================== STOPWORD HASH TABLE ===================== */
static char *stop_table[STOP_HASH_SIZE];

static void load_stopwords(const char *data, int len) {
    int i = 0;
    while (i < len) {
        /* skip whitespace */
        while (i < len && (data[i] == ' ' || data[i] == '\t' || data[i] == '\n' || data[i] == '\r')) i++;
        if (i >= len) break;
        int start = i;
        while (i < len && data[i] != ' ' && data[i] != '\t' && data[i] != '\n' && data[i] != '\r') i++;
        int wlen = i - start;
        if (wlen > 0) {
            char *w = str_alloc(wlen);
            memcpy(w, data + start, wlen);
            w[wlen] = '\0';
            unsigned int h = djb2_hash(w) % STOP_HASH_SIZE;
            while (stop_table[h]) h = (h + 1) % STOP_HASH_SIZE;
            stop_table[h] = w;
        }
    }
}

static inline int is_stopword(const char *word) {
    unsigned int h = djb2_hash(word) % STOP_HASH_SIZE;
    while (stop_table[h]) {
        if (strcmp(stop_table[h], word) == 0) return 1;
        h = (h + 1) % STOP_HASH_SIZE;
    }
    return 0;
}

/* ===================== FLAT SPARSE VECTOR STORAGE ===================== */
/*
 * All sentence sparse vectors are stored in two flat arrays:
 *   flat_indices[]: dictionary indices (sorted) for all sentences concatenated
 *   flat_values[]:  corresponding L2-normalized TF values (float)
 * Per-sentence metadata:
 *   sent_sparse_offset[i]: start index into flat_indices/flat_values
 *   sent_sparse_nnz[i]:    number of non-zero entries
 */
static int *flat_indices = NULL;
static float *flat_values = NULL;
static int flat_total = 0;
static int flat_cap = 0;

static int *sent_sparse_offset = NULL;
static int *sent_sparse_nnz = NULL;

/* Structural vectors: flat array of 7 doubles per sentence */
static double *sent_struct = NULL;  /* sentence_count * 7 */

/* ===================== SENTENCE SPLITTING ===================== */
/* Sentence info: start offset and length in original doc */
typedef struct {
    int start;  /* offset into doc_orig */
    int len;    /* includes the delimiter character */
} SentInfo;

static SentInfo *sent_info = NULL;
static int sentence_count = 0;
static int sentence_cap = 0;

/* ===================== MAIN ===================== */

/* Per-sentence word data for structural vector computation */
typedef struct {
    int word_count;
    int total_char_len;       /* sum of word lengths */
    double total_len_sq;      /* sum of wlen^2 */
    double total_vowel_ratio; /* sum of vowel_ratio per word */
} SentWordStats;

static SentWordStats *sent_word_stats = NULL;

/* Output buffer */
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

/* ===================== SCORING ===================== */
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

/* ===================== INSERTION SORT for small int arrays ===================== */
static void isort_int(int *arr, int n) {
    for (int i = 1; i < n; i++) {
        int key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

int main(void) {
    init_char_flags();

    /* ---- Read stopList.txt with single fread ---- */
    {
        FILE *f = fopen("stopList.txt", "r");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            char *buf = malloc(sz + 1);
            sz = fread(buf, 1, sz, f);
            buf[sz] = '\0';
            fclose(f);
            load_stopwords(buf, (int)sz);
            free(buf);
        }
    }

    /* ---- Read document.txt with single fread ---- */
    FILE *f = fopen("document.txt", "r");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *doc_orig = malloc(fsize + 1);
    fsize = fread(doc_orig, 1, fsize, f);
    doc_orig[fsize] = '\0';
    fclose(f);

    /* ---- Read query from stdin ---- */
    char query[10000];
    double alpha;
    int K;
    if (!fgets(query, sizeof(query), stdin)) return 1;
    int qlen = (int)strlen(query);
    if (qlen > 0 && query[qlen - 1] == '\n') query[--qlen] = '\0';
    if (scanf("%lf", &alpha) != 1) return 1;
    if (scanf("%d", &K) != 1) return 1;

    /* ---- Split sentences (just record offsets, don't modify doc) ---- */
    sentence_cap = INITIAL_SENTENCES;
    sent_info = malloc(sentence_cap * sizeof(SentInfo));
    sentence_count = 0;
    {
        int start = 0;
        for (int i = 0; i < (int)fsize; i++) {
            char c = doc_orig[i];
            if (c == '.' || c == '?' || c == '!' || c == '\n') {
                int len = i - start + 1;  /* includes delimiter */
                if (sentence_count >= sentence_cap) {
                    sentence_cap *= 2;
                    sent_info = realloc(sent_info, sentence_cap * sizeof(SentInfo));
                }
                sent_info[sentence_count].start = start;
                sent_info[sentence_count].len = len;
                sentence_count++;
                start = i + 1;
            }
        }
        if (start < (int)fsize) {
            if (sentence_count >= sentence_cap) {
                sentence_cap *= 2;
                sent_info = realloc(sent_info, sentence_cap * sizeof(SentInfo));
            }
            sent_info[sentence_count].start = start;
            sent_info[sentence_count].len = (int)fsize - start;
            sentence_count++;
        }
    }

    /* ---- Allocate string pool ---- */
    str_pool_cap = STR_POOL_SIZE;
    str_pool = malloc(str_pool_cap);

    /* ---- PASS 1: Tokenize all sentences, build dictionary, count sparse sizes ---- */
    /* For each sentence, we tokenize, filter stopwords, insert into dictionary,
       and store dict_indices temporarily. We need to know nnz per sentence to
       allocate the flat arrays. */

    /* Temporary storage for dict indices per sentence */
    int *all_word_indices = malloc((int)fsize * sizeof(int));  /* upper bound */
    int *sent_word_start = malloc((sentence_count + 1) * sizeof(int));
    int total_words = 0;

    /* Also compute structural vector stats during this pass */
    sent_word_stats = malloc(sentence_count * sizeof(SentWordStats));

    char wordbuf[256];

    for (int si = 0; si < sentence_count; si++) {
        sent_word_start[si] = total_words;
        const char *text = doc_orig + sent_info[si].start;
        int slen = sent_info[si].len;

        int word_count = 0;
        double total_len_sq = 0;
        double total_vowel_ratio = 0;
        int total_char_len = 0;

        int i = 0;
        while (i < slen) {
            /* skip separators */
            while (i < slen && (char_flags[(unsigned char)text[i]] & CF_SEP)) i++;
            if (i >= slen) break;
            int wstart = i;
            while (i < slen && !(char_flags[(unsigned char)text[i]] & CF_SEP)) i++;
            int wlen = i - wstart;
            if (wlen <= 0) continue;
            int blen = wlen < 255 ? wlen : 255;

            /* lowercase into wordbuf */
            for (int j = 0; j < blen; j++) {
                unsigned char c = text[wstart + j];
                wordbuf[j] = (c >= 'A' && c <= 'Z') ? c + 32 : c;
            }
            wordbuf[blen] = '\0';

            if (!is_stopword(wordbuf)) {
                /* Insert into dictionary */
                int idx = dict_insert(wordbuf, blen);
                all_word_indices[total_words++] = idx;
                word_count++;
                total_char_len += blen;
                total_len_sq += (double)blen * blen;

                /* Count vowels in the lowercase word */
                int vowels = 0;
                for (int j = 0; j < blen; j++) {
                    if (char_flags[(unsigned char)wordbuf[j]] & CF_VOWEL) vowels++;
                }
                total_vowel_ratio += (double)vowels / blen;
            }
        }

        sent_word_stats[si].word_count = word_count;
        sent_word_stats[si].total_char_len = total_char_len;
        sent_word_stats[si].total_len_sq = total_len_sq;
        sent_word_stats[si].total_vowel_ratio = total_vowel_ratio;
    }
    sent_word_start[sentence_count] = total_words;

    /* ---- PASS 2: Build flat sparse vectors ---- */
    /* For each sentence, sort its dict_indices, compute TF, L2-normalize, store in flat arrays */

    /* First, count total nnz (upper bound = total_words, actual may be less due to duplicates) */
    flat_cap = total_words;  /* upper bound */
    flat_indices = malloc(flat_cap * sizeof(int));
    flat_values = malloc(flat_cap * sizeof(float));
    flat_total = 0;

    sent_sparse_offset = malloc(sentence_count * sizeof(int));
    sent_sparse_nnz = malloc(sentence_count * sizeof(int));

    /* Temp buffer for sorting */
    int *sort_buf = malloc((total_words > 0 ? total_words : 1) * sizeof(int));

    for (int si = 0; si < sentence_count; si++) {
        int wstart = sent_word_start[si];
        int wend = sent_word_start[si + 1];
        int n = wend - wstart;

        sent_sparse_offset[si] = flat_total;

        if (n == 0) {
            sent_sparse_nnz[si] = 0;
            continue;
        }

        /* Copy and sort dict indices for this sentence */
        memcpy(sort_buf, all_word_indices + wstart, n * sizeof(int));
        if (n <= 32) {
            isort_int(sort_buf, n);
        } else {
            /* Use a simple approach for larger: qsort is fine, or radix for very large */
            /* For typical sentence lengths (<100 words), insertion sort is fast enough */
            isort_int(sort_buf, n);
        }

        /* Count unique and compute TF, then L2-normalize */
        int nnz = 0;
        double norm_sq = 0;
        int i = 0;
        while (i < n) {
            int cur = sort_buf[i];
            int tf = 0;
            while (i < n && sort_buf[i] == cur) { tf++; i++; }
            flat_indices[flat_total + nnz] = cur;
            flat_values[flat_total + nnz] = (float)tf;  /* will normalize below */
            norm_sq += (double)tf * tf;
            nnz++;
        }

        /* L2 normalize */
        if (norm_sq > 0) {
            float inv_norm = (float)(1.0 / sqrt(norm_sq));
            for (int k = 0; k < nnz; k++) {
                flat_values[flat_total + k] *= inv_norm;
            }
        }

        sent_sparse_nnz[si] = nnz;
        flat_total += nnz;
    }

    free(sort_buf);
    free(all_word_indices);
    free(sent_word_start);

    /* ---- Compute structural vectors ---- */
    sent_struct = malloc(sentence_count * 7 * sizeof(double));

    for (int si = 0; si < sentence_count; si++) {
        double *vec = sent_struct + si * 7;
        int n = sent_word_stats[si].word_count;

        if (n == 0) {
            memset(vec, 0, 7 * sizeof(double));
            continue;
        }

        double avg_len = (double)sent_word_stats[si].total_char_len / n;
        double variance = sent_word_stats[si].total_len_sq / n - avg_len * avg_len;
        double avg_vowel = sent_word_stats[si].total_vowel_ratio / n;

        /* Punct/upper/digit density from original text */
        const char *orig = doc_orig + sent_info[si].start;
        int slen = sent_info[si].len;
        int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
        for (int i = 0; i < slen; i++) {
            unsigned char c = orig[i];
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

        /* Min-max normalize in place */
        double mn = vec[0], mx = vec[0];
        for (int i = 1; i < 7; i++) {
            if (vec[i] < mn) mn = vec[i];
            if (vec[i] > mx) mx = vec[i];
        }
        double range = mx - mn;
        if (range == 0) {
            memset(vec, 0, 7 * sizeof(double));
        } else {
            double inv_range = 1.0 / range;
            for (int i = 0; i < 7; i++) vec[i] = (vec[i] - mn) * inv_range;
        }
    }

    free(sent_word_stats);

    /* ---- Process query ---- */
    /* Tokenize query, look up words in existing dictionary */
    int *q_indices = malloc(1024 * sizeof(int));
    int q_word_count = 0;
    int q_indices_cap = 1024;

    /* For structural vector of query */
    int q_total_char_len = 0;
    double q_total_len_sq = 0;
    double q_total_vowel_ratio = 0;
    int q_effective_words = 0;

    {
        int i = 0;
        while (i < qlen) {
            while (i < qlen && (char_flags[(unsigned char)query[i]] & CF_SEP)) i++;
            if (i >= qlen) break;
            int wstart = i;
            while (i < qlen && !(char_flags[(unsigned char)query[i]] & CF_SEP)) i++;
            int wlen = i - wstart;
            if (wlen <= 0) continue;
            int blen = wlen < 255 ? wlen : 255;

            for (int j = 0; j < blen; j++) {
                unsigned char c = query[wstart + j];
                wordbuf[j] = (c >= 'A' && c <= 'Z') ? c + 32 : c;
            }
            wordbuf[blen] = '\0';

            if (!is_stopword(wordbuf)) {
                q_effective_words++;
                q_total_char_len += blen;
                q_total_len_sq += (double)blen * blen;

                int vowels = 0;
                for (int j = 0; j < blen; j++) {
                    if (char_flags[(unsigned char)wordbuf[j]] & CF_VOWEL) vowels++;
                }
                q_total_vowel_ratio += (double)vowels / blen;

                /* Look up in dictionary (don't insert) */
                int idx = dict_lookup(wordbuf);
                if (idx >= 0) {
                    if (q_word_count >= q_indices_cap) {
                        q_indices_cap *= 2;
                        q_indices = realloc(q_indices, q_indices_cap * sizeof(int));
                    }
                    q_indices[q_word_count++] = idx;
                }
            }
        }
    }

    /* Build query sparse semantic vector */
    int *q_sem_indices = NULL;
    float *q_sem_values = NULL;
    int q_sem_nnz = 0;

    if (q_word_count > 0) {
        /* Sort query indices */
        if (q_word_count <= 32) {
            isort_int(q_indices, q_word_count);
        } else {
            isort_int(q_indices, q_word_count);
        }

        q_sem_indices = malloc(q_word_count * sizeof(int));
        q_sem_values = malloc(q_word_count * sizeof(float));
        double norm_sq = 0;
        int i = 0;
        while (i < q_word_count) {
            int cur = q_indices[i];
            int tf = 0;
            while (i < q_word_count && q_indices[i] == cur) { tf++; i++; }
            q_sem_indices[q_sem_nnz] = cur;
            q_sem_values[q_sem_nnz] = (float)tf;
            norm_sq += (double)tf * tf;
            q_sem_nnz++;
        }
        if (norm_sq > 0) {
            float inv_norm = (float)(1.0 / sqrt(norm_sq));
            for (int k = 0; k < q_sem_nnz; k++) {
                q_sem_values[k] *= inv_norm;
            }
        }
    }
    free(q_indices);

    /* Build query structural vector */
    double q_struct[7];
    if (q_effective_words == 0) {
        memset(q_struct, 0, 7 * sizeof(double));
    } else {
        double avg_len = (double)q_total_char_len / q_effective_words;
        double variance = q_total_len_sq / q_effective_words - avg_len * avg_len;
        double avg_vowel = q_total_vowel_ratio / q_effective_words;

        int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
        for (int i = 0; i < qlen; i++) {
            unsigned char c = query[i];
            if (!(char_flags[c] & CF_SPACE)) {
                effective_chars++;
                if (char_flags[c] & CF_PUNCT) punct_count++;
                if (char_flags[c] & CF_UPPER) upper_count++;
                if (char_flags[c] & CF_DIGIT) digit_count++;
            }
        }

        q_struct[0] = avg_len;
        q_struct[1] = variance;
        q_struct[2] = (double)q_effective_words;
        q_struct[3] = avg_vowel;
        q_struct[4] = effective_chars > 0 ? (double)punct_count / effective_chars : 0;
        q_struct[5] = effective_chars > 0 ? (double)upper_count / effective_chars : 0;
        q_struct[6] = effective_chars > 0 ? (double)digit_count / effective_chars : 0;

        /* Min-max normalize */
        double mn = q_struct[0], mx = q_struct[0];
        for (int i = 1; i < 7; i++) {
            if (q_struct[i] < mn) mn = q_struct[i];
            if (q_struct[i] > mx) mx = q_struct[i];
        }
        double range = mx - mn;
        if (range == 0) {
            memset(q_struct, 0, 7 * sizeof(double));
        } else {
            double inv_range = 1.0 / range;
            for (int i = 0; i < 7; i++) q_struct[i] = (q_struct[i] - mn) * inv_range;
        }
    }

    /* ---- Scoring loop ---- */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) { flush_out(); return 0; }

    ScoreEntry *heap = malloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    /* Precompute query struct norm for cosine */
    double q_na = 0;
    for (int i = 0; i < 7; i++) q_na += q_struct[i] * q_struct[i];
    double q_struct_norm = sqrt(q_na);

    double one_minus_alpha = 1.0 - alpha;

    for (int si = 0; si < sentence_count; si++) {
        /* Sparse cosine similarity (semantic) */
        double s_sem = 0;
        if (q_sem_nnz > 0 && sent_sparse_nnz[si] > 0) {
            const int * restrict si_idx = flat_indices + sent_sparse_offset[si];
            const float * restrict si_val = flat_values + sent_sparse_offset[si];
            int si_nnz = sent_sparse_nnz[si];

            int qi = 0, di = 0;
            while (qi < q_sem_nnz && di < si_nnz) {
                int qidx = q_sem_indices[qi];
                int didx = si_idx[di];
                if (qidx == didx) {
                    s_sem += (double)q_sem_values[qi] * (double)si_val[di];
                    qi++; di++;
                } else if (qidx < didx) {
                    qi++;
                } else {
                    di++;
                }
            }
        }

        /* Dense cosine similarity (structural, 7-dim) */
        double s_struct = 0;
        const double *sv = sent_struct + si * 7;
        double dot = 0, nb = 0;
        for (int i = 0; i < 7; i++) {
            dot += q_struct[i] * sv[i];
            nb += sv[i] * sv[i];
        }
        if (q_na > 0 && nb > 0) {
            s_struct = dot / (q_struct_norm * sqrt(nb));
        }

        double score = alpha * s_sem + one_minus_alpha * s_struct;

        /* Min-heap for top-K */
        if (__builtin_expect(heap_size < K, 0)) {
            heap[heap_size].index = si;
            heap[heap_size].score = score;
            heap_size++;
            heap_sift_up(heap, heap_size - 1);
        } else if (score > heap[0].score || (score == heap[0].score && si < heap[0].index)) {
            heap[0].index = si;
            heap[0].score = score;
            heap_sift_down(heap, heap_size, 0);
        }
    }

    /* Sort K results */
    qsort(heap, heap_size, sizeof(ScoreEntry), score_compare);

    /* ---- Output ---- */
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = doc_orig + sent_info[idx].start;
        int slen = sent_info[idx].len;
        /* skip leading whitespace */
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        /* find actual end: exclude the delimiter (.?!\n) at the end */
        int end = slen;
        /* The sentence includes the delimiter; we need to output the original text
           WITHOUT the delimiter (consistent with original retriever.c behavior).
           Actually looking at the original: it null-terminates at the delimiter, then
           outputs from start to end excluding trailing nulls. The delimiter is replaced
           by \0 and not printed. So we should exclude the last char (delimiter). */
        /* But wait - the expected output shows "Evaluating the robustness of code generation is important for reliability."
           which INCLUDES the period. Let me re-read the original code... */
        /* In original: doc[i] = '\0' replaces delimiter. Then output uses doc_orig which
           still has the original char. The length is i - start + 1 which INCLUDES the
           delimiter position. So the delimiter IS output from doc_orig. */
        /* So we should output the full text including delimiter, just skip leading whitespace */
        if (end > start) {
            out_str(s + start, end - start);
        }
    }
    flush_out();

    /* No cleanup - program is about to exit */
    return 0;
}
