/*
 * retriever_v4_mmap.c
 * Optimized vector-similarity document retrieval.
 * Key optimizations:
 *   - mmap() for zero-copy file I/O
 *   - Single arena allocator (no free() calls)
 *   - Zero-copy tokenization: lowercase copy of doc, store (ptr, len) pairs
 *   - Open-addressing hash tables (better cache locality)
 *   - __attribute__((hot)) on scoring functions
 *   - __builtin_expect for branch prediction
 *   - Direct write() syscall for output
 *   - float instead of double for sparse vectors (faster SIMD)
 *   - Precomputed char_flags lookup table
 *
 * Compile: gcc -O2 -march=native -o retriever.exe retriever_v4_mmap.c -lm
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>

/* ============================================================
 * Arena Allocator
 * ============================================================ */
#define ARENA_SIZE (64 * 1024 * 1024) /* 64 MB */

static char *arena_base;
static char *arena_ptr;
static char *arena_end;

static void arena_init(void) {
    arena_base = (char *)mmap(NULL, ARENA_SIZE, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    arena_ptr = arena_base;
    arena_end = arena_base + ARENA_SIZE;
}

static inline void *arena_alloc(size_t size) {
    /* Align to 8 bytes */
    size = (size + 7) & ~(size_t)7;
    char *p = arena_ptr;
    arena_ptr += size;
    return p;
}

/* ============================================================
 * Character Classification Table
 * ============================================================ */
static unsigned char char_flags[256];
#define CF_SPACE  1
#define CF_PUNCT  2
#define CF_UPPER  4
#define CF_DIGIT  8
#define CF_VOWEL  16
#define CF_SEP    32  /* separator for tokenization */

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
    /* separator = space or (punct and not apostrophe) */
    for (int i = 0; i < 256; i++) {
        if ((char_flags[i] & CF_SPACE) || ((char_flags[i] & CF_PUNCT) && i != '\''))
            char_flags[i] |= CF_SEP;
    }
}

/* Fast tolower table */
static unsigned char to_lower[256];
static void init_to_lower(void) {
    for (int i = 0; i < 256; i++)
        to_lower[i] = (i >= 'A' && i <= 'Z') ? (unsigned char)(i + 32) : (unsigned char)i;
}

/* ============================================================
 * Stopword Hash Table (Open Addressing)
 * ============================================================ */
#define STOP_HASH_SIZE 2048  /* power of 2 for fast modulo */
#define STOP_HASH_MASK (STOP_HASH_SIZE - 1)

typedef struct {
    const char *word;
    int len;
} StopEntry;

static StopEntry stop_table[STOP_HASH_SIZE];

static inline unsigned int hash_bytes(const char *str, int len) {
    unsigned int hash = 5381;
    for (int i = 0; i < len; i++)
        hash = ((hash << 5) + hash) + (unsigned char)str[i];
    return hash;
}

static inline unsigned int hash_str(const char *str) {
    unsigned int hash = 5381;
    while (*str)
        hash = ((hash << 5) + hash) + (unsigned char)*str++;
    return hash;
}

static void load_stopwords_mmap(const char *filename) {
    int fd = open(filename, O_RDONLY);
    if (__builtin_expect(fd < 0, 0)) return;
    struct stat st;
    fstat(fd, &st);
    if (st.st_size == 0) { close(fd); return; }
    const char *data = (const char *)mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) return;

    /* Parse stopwords from mmap'd data */
    int i = 0, n = (int)st.st_size;
    while (i < n) {
        /* skip whitespace */
        while (i < n && (char_flags[(unsigned char)data[i]] & CF_SPACE)) i++;
        if (i >= n) break;
        int start = i;
        while (i < n && !(char_flags[(unsigned char)data[i]] & CF_SPACE)) i++;
        int wlen = i - start;
        /* Copy word into arena */
        char *w = (char *)arena_alloc(wlen + 1);
        memcpy(w, data + start, wlen);
        w[wlen] = '\0';
        /* Insert into hash table with linear probing */
        unsigned int h = hash_bytes(w, wlen) & STOP_HASH_MASK;
        while (stop_table[h].word) {
            h = (h + 1) & STOP_HASH_MASK;
        }
        stop_table[h].word = w;
        stop_table[h].len = wlen;
    }
    munmap((void *)data, st.st_size);
}

static inline int is_stopword_n(const char *word, int len) {
    unsigned int h = hash_bytes(word, len) & STOP_HASH_MASK;
    while (stop_table[h].word) {
        if (stop_table[h].len == len && memcmp(stop_table[h].word, word, len) == 0)
            return 1;
        h = (h + 1) & STOP_HASH_MASK;
    }
    return 0;
}

/* ============================================================
 * Dictionary Hash Table (Open Addressing)
 * ============================================================ */
#define DICT_HASH_SIZE 131072  /* power of 2 */
#define DICT_HASH_MASK (DICT_HASH_SIZE - 1)

typedef struct {
    const char *word;
    int len;
    int index;  /* -1 = empty */
} DictEntry;

static DictEntry dict_table[DICT_HASH_SIZE];
static int dict_size = 0;

static void dict_init(void) {
    for (int i = 0; i < DICT_HASH_SIZE; i++)
        dict_table[i].index = -1;
}

/* Insert a word into dictionary. Word must already be in arena (persistent). */
static inline int dict_insert_n(const char *word, int len) {
    unsigned int h = hash_bytes(word, len) & DICT_HASH_MASK;
    while (dict_table[h].index >= 0) {
        if (dict_table[h].len == len && memcmp(dict_table[h].word, word, len) == 0)
            return dict_table[h].index;
        h = (h + 1) & DICT_HASH_MASK;
    }
    dict_table[h].word = word;
    dict_table[h].len = len;
    dict_table[h].index = dict_size;
    return dict_size++;
}

/* Lookup only - returns -1 if not found */
static inline int dict_lookup_n(const char *word, int len) {
    unsigned int h = hash_bytes(word, len) & DICT_HASH_MASK;
    while (dict_table[h].index >= 0) {
        if (dict_table[h].len == len && memcmp(dict_table[h].word, word, len) == 0)
            return dict_table[h].index;
        h = (h + 1) & DICT_HASH_MASK;
    }
    return -1;
}

/* ============================================================
 * Sentence and Token Structures
 * ============================================================ */
typedef struct {
    const char *start;  /* pointer into lowercased doc copy */
    int len;
} Token;

typedef struct {
    int *indices;
    float *values;
    int nnz;
} SparseVec;

typedef struct {
    const char *orig_text;  /* pointer into original mmap'd/copied doc */
    int orig_len;           /* length of sentence text (includes up to delimiter) */
    Token *tokens;
    int token_count;
    int *dict_indices;      /* dictionary index per token */
    SparseVec semantic;
    double struct_norm[7];
} Sentence;

static Sentence *sentences;
static int sentence_count = 0;
static int sentence_cap = 0;

/* ============================================================
 * Document Processing
 * ============================================================ */

/* Split document into sentences at . ? ! \n
 * doc_orig: original text (for structural vectors)
 * doc_lower: lowercased copy (for tokenization)
 * Both have same length and alignment.
 */
static void split_and_tokenize(const char *doc_orig, char *doc_lower, int doc_len) {
    /* First pass: count sentences for preallocation */
    int est_sentences = 0;
    for (int i = 0; i < doc_len; i++) {
        char c = doc_orig[i];
        if (c == '.' || c == '?' || c == '!' || c == '\n')
            est_sentences++;
    }
    est_sentences += 2;

    sentence_cap = est_sentences;
    sentences = (Sentence *)arena_alloc(sentence_cap * sizeof(Sentence));

    /* Second pass: split and tokenize in one go */
    int start = 0;
    for (int i = 0; i < doc_len; i++) {
        char c = doc_orig[i];
        if (c == '.' || c == '?' || c == '!' || c == '\n') {
            int slen = i - start + 1;  /* include the delimiter position */
            if (slen > 0) {
                Sentence *s = &sentences[sentence_count];
                s->orig_text = doc_orig + start;
                s->orig_len = slen;

                /* Tokenize from lowercased copy */
                const char *text = doc_lower + start;
                /* Count tokens first (quick scan) */
                int tcap = 16;
                Token *toks = (Token *)arena_alloc(tcap * sizeof(Token));
                int tcount = 0;
                int j = 0;
                while (j < slen) {
                    while (j < slen && (char_flags[(unsigned char)text[j]] & CF_SEP)) j++;
                    if (j >= slen) break;
                    int ws = j;
                    while (j < slen && !(char_flags[(unsigned char)text[j]] & CF_SEP)) j++;
                    int wlen = j - ws;
                    if (wlen > 0 && !is_stopword_n(text + ws, wlen)) {
                        if (__builtin_expect(tcount >= tcap, 0)) {
                            /* Extend: allocate new larger array */
                            int new_cap = tcap * 2;
                            Token *new_toks = (Token *)arena_alloc(new_cap * sizeof(Token));
                            memcpy(new_toks, toks, tcount * sizeof(Token));
                            toks = new_toks;
                            tcap = new_cap;
                        }
                        toks[tcount].start = text + ws;
                        toks[tcount].len = wlen;
                        tcount++;
                    }
                }
                s->tokens = toks;
                s->token_count = tcount;
                sentence_count++;
            }
            start = i + 1;
        }
    }
    /* Handle trailing text without delimiter */
    if (start < doc_len) {
        int slen = doc_len - start;
        Sentence *s = &sentences[sentence_count];
        s->orig_text = doc_orig + start;
        s->orig_len = slen;
        const char *text = doc_lower + start;
        int tcap = 16;
        Token *toks = (Token *)arena_alloc(tcap * sizeof(Token));
        int tcount = 0;
        int j = 0;
        while (j < slen) {
            while (j < slen && (char_flags[(unsigned char)text[j]] & CF_SEP)) j++;
            if (j >= slen) break;
            int ws = j;
            while (j < slen && !(char_flags[(unsigned char)text[j]] & CF_SEP)) j++;
            int wlen = j - ws;
            if (wlen > 0 && !is_stopword_n(text + ws, wlen)) {
                if (__builtin_expect(tcount >= tcap, 0)) {
                    int new_cap = tcap * 2;
                    Token *new_toks = (Token *)arena_alloc(new_cap * sizeof(Token));
                    memcpy(new_toks, toks, tcount * sizeof(Token));
                    toks = new_toks;
                    tcap = new_cap;
                }
                toks[tcount].start = text + ws;
                toks[tcount].len = wlen;
                tcount++;
            }
        }
        s->tokens = toks;
        s->token_count = tcount;
        sentence_count++;
    }
}

/* ============================================================
 * Dictionary Building
 * ============================================================ */
static void build_dictionary(void) {
    for (int i = 0; i < sentence_count; i++) {
        Sentence *s = &sentences[i];
        s->dict_indices = (int *)arena_alloc(s->token_count * sizeof(int));
        for (int j = 0; j < s->token_count; j++) {
            s->dict_indices[j] = dict_insert_n(s->tokens[j].start, s->tokens[j].len);
        }
    }
}

/* ============================================================
 * Sparse Semantic Vectors
 * ============================================================ */
static int int_compare(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}

static void compute_sparse_semantic(Sentence *s) {
    int n = s->token_count;
    if (__builtin_expect(n == 0, 0)) {
        s->semantic.indices = NULL;
        s->semantic.values = NULL;
        s->semantic.nnz = 0;
        return;
    }
    /* Sort dict_indices to group same indices */
    int *tmp = (int *)arena_alloc(n * sizeof(int));
    memcpy(tmp, s->dict_indices, n * sizeof(int));
    qsort(tmp, n, sizeof(int), int_compare);

    /* Count unique */
    int nnz = 1;
    for (int i = 1; i < n; i++)
        if (tmp[i] != tmp[i-1]) nnz++;

    int *indices = (int *)arena_alloc(nnz * sizeof(int));
    float *values = (float *)arena_alloc(nnz * sizeof(float));
    int k = 0;
    int i = 0;
    while (i < n) {
        int cur = tmp[i];
        int tf = 0;
        while (i < n && tmp[i] == cur) { tf++; i++; }
        indices[k] = cur;
        values[k] = (float)tf;
        k++;
    }
    /* L2 normalize */
    float norm_sq = 0;
    for (int j = 0; j < nnz; j++) norm_sq += values[j] * values[j];
    float norm = sqrtf(norm_sq);
    if (__builtin_expect(norm > 0, 1)) {
        float inv_norm = 1.0f / norm;
        for (int j = 0; j < nnz; j++) values[j] *= inv_norm;
    }
    s->semantic.indices = indices;
    s->semantic.values = values;
    s->semantic.nnz = nnz;
}

/* Query semantic vector - only includes words already in dictionary */
static void compute_sparse_semantic_query(Token *tokens, int token_count, SparseVec *sv) {
    if (__builtin_expect(token_count == 0, 0)) {
        sv->indices = NULL;
        sv->values = NULL;
        sv->nnz = 0;
        return;
    }
    int *tmp = (int *)arena_alloc(token_count * sizeof(int));
    int count = 0;
    for (int j = 0; j < token_count; j++) {
        int idx = dict_lookup_n(tokens[j].start, tokens[j].len);
        if (idx >= 0) tmp[count++] = idx;
    }
    if (__builtin_expect(count == 0, 0)) {
        sv->indices = NULL;
        sv->values = NULL;
        sv->nnz = 0;
        return;
    }
    qsort(tmp, count, sizeof(int), int_compare);

    /* Count unique */
    int nnz = 1;
    for (int i = 1; i < count; i++)
        if (tmp[i] != tmp[i-1]) nnz++;

    int *indices = (int *)arena_alloc(nnz * sizeof(int));
    float *values = (float *)arena_alloc(nnz * sizeof(float));
    int k = 0, i = 0;
    while (i < count) {
        int cur = tmp[i];
        int tf = 0;
        while (i < count && tmp[i] == cur) { tf++; i++; }
        indices[k] = cur;
        values[k] = (float)tf;
        k++;
    }
    float norm_sq = 0;
    for (int j = 0; j < nnz; j++) norm_sq += values[j] * values[j];
    float norm = sqrtf(norm_sq);
    if (__builtin_expect(norm > 0, 1)) {
        float inv_norm = 1.0f / norm;
        for (int j = 0; j < nnz; j++) values[j] *= inv_norm;
    }
    sv->indices = indices;
    sv->values = values;
    sv->nnz = nnz;
}

/* ============================================================
 * Scoring Functions
 * ============================================================ */
__attribute__((hot))
static inline double sparse_cosine(const SparseVec *a, const SparseVec *b) {
    if (__builtin_expect(a->nnz == 0 || b->nnz == 0, 0)) return 0;
    float dot = 0;
    int i = 0, j = 0;
    const int an = a->nnz, bn = b->nnz;
    const int *ai = a->indices, *bi = b->indices;
    const float *av = a->values, *bv = b->values;
    while (i < an && j < bn) {
        if (ai[i] == bi[j]) {
            dot += av[i] * bv[j];
            i++; j++;
        } else if (ai[i] < bi[j]) {
            i++;
        } else {
            j++;
        }
    }
    return (double)dot;
}

/* ============================================================
 * Structural Vectors
 * ============================================================ */
static void compute_structural_vector(Sentence *s, double *vec) {
    int n = s->token_count;
    if (__builtin_expect(n == 0, 0)) {
        memset(vec, 0, 7 * sizeof(double));
        return;
    }
    double total_len = 0, total_len_sq = 0, total_vowel_ratio = 0;
    for (int i = 0; i < n; i++) {
        int wlen = s->tokens[i].len;
        total_len += wlen;
        total_len_sq += (double)wlen * wlen;
        int vowels = 0;
        const char *w = s->tokens[i].start;
        for (int j = 0; j < wlen; j++) {
            if (char_flags[(unsigned char)w[j]] & CF_VOWEL) vowels++;
        }
        total_vowel_ratio += (double)vowels / wlen;
    }
    double avg_len = total_len / n;
    double variance = total_len_sq / n - avg_len * avg_len;
    double avg_vowel = total_vowel_ratio / n;

    /* Use original text for punct/upper/digit density */
    int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
    const char *orig = s->orig_text;
    int orig_len = s->orig_len;
    for (int i = 0; i < orig_len; i++) {
        unsigned char c = (unsigned char)orig[i];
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
    if (__builtin_expect(range == 0, 0)) {
        memset(out, 0, 7 * sizeof(double));
        return;
    }
    double inv_range = 1.0 / range;
    for (int i = 0; i < 7; i++) out[i] = (vec[i] - mn) * inv_range;
}

__attribute__((hot))
static inline double cosine_similarity_7(const double *a, const double *b) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < 7; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (__builtin_expect(na == 0 || nb == 0, 0)) return 0;
    return dot / sqrt(na * nb);
}

/* ============================================================
 * Min-Heap for Top-K
 * ============================================================ */
typedef struct {
    int index;
    double score;
} ScoreEntry;

static inline int heap_less(const ScoreEntry *a, const ScoreEntry *b) {
    if (a->score != b->score) return a->score < b->score;
    return a->index > b->index;
}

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

/* ============================================================
 * Output
 * ============================================================ */
static char out_buf[1 << 20];
static int out_pos = 0;

static void flush_out(void) {
    if (out_pos > 0) {
        write(STDOUT_FILENO, out_buf, out_pos);
        out_pos = 0;
    }
}

static inline void out_str(const char *s, int len) {
    if (__builtin_expect(out_pos + len + 1 > (int)sizeof(out_buf), 0)) flush_out();
    memcpy(out_buf + out_pos, s, len);
    out_pos += len;
    out_buf[out_pos++] = '\n';
}

/* ============================================================
 * Main
 * ============================================================ */
int main(void) {
    arena_init();
    init_char_flags();
    init_to_lower();
    dict_init();
    memset(stop_table, 0, sizeof(stop_table));

    load_stopwords_mmap("stopList.txt");

    /* mmap document.txt */
    int doc_fd = open("document.txt", O_RDONLY);
    if (__builtin_expect(doc_fd < 0, 0)) return 1;
    struct stat doc_stat;
    fstat(doc_fd, &doc_stat);
    int doc_len = (int)doc_stat.st_size;
    const char *doc_orig = (const char *)mmap(NULL, doc_len, PROT_READ, MAP_PRIVATE, doc_fd, 0);
    close(doc_fd);
    if (__builtin_expect(doc_orig == MAP_FAILED, 0)) return 1;

    /* Advise kernel to read ahead */
    madvise((void *)doc_orig, doc_len, MADV_SEQUENTIAL);

    /* Create lowercased copy of document in arena */
    char *doc_lower = (char *)arena_alloc(doc_len + 1);
    for (int i = 0; i < doc_len; i++)
        doc_lower[i] = to_lower[(unsigned char)doc_orig[i]];
    doc_lower[doc_len] = '\0';

    /* Read query from stdin */
    char query[10000];
    if (!fgets(query, sizeof(query), stdin)) return 0;
    int qlen = (int)strlen(query);
    if (qlen > 0 && query[qlen - 1] == '\n') query[--qlen] = '\0';
    double alpha;
    int K;
    scanf("%lf", &alpha);
    scanf("%d", &K);

    /* Split and tokenize in one pass */
    split_and_tokenize(doc_orig, doc_lower, doc_len);

    /* Build dictionary (inserts all words, assigns indices) */
    build_dictionary();

    /* Compute semantic vectors */
    for (int i = 0; i < sentence_count; i++) {
        compute_sparse_semantic(&sentences[i]);
    }

    /* Compute structural vectors */
    double tmp_struct[7];
    for (int i = 0; i < sentence_count; i++) {
        compute_structural_vector(&sentences[i], tmp_struct);
        minmax_normalize(tmp_struct, sentences[i].struct_norm);
    }

    /* Process query: tokenize */
    /* Make lowercased copy of query */
    char query_lower[10000];
    for (int i = 0; i <= qlen; i++)
        query_lower[i] = to_lower[(unsigned char)query[i]];

    int qtcap = 32;
    Token *qtoks = (Token *)arena_alloc(qtcap * sizeof(Token));
    int qtcount = 0;
    {
        int j = 0;
        while (j < qlen) {
            while (j < qlen && (char_flags[(unsigned char)query_lower[j]] & CF_SEP)) j++;
            if (j >= qlen) break;
            int ws = j;
            while (j < qlen && !(char_flags[(unsigned char)query_lower[j]] & CF_SEP)) j++;
            int wlen = j - ws;
            if (wlen > 0 && !is_stopword_n(query_lower + ws, wlen)) {
                if (__builtin_expect(qtcount >= qtcap, 0)) {
                    int new_cap = qtcap * 2;
                    Token *new_toks = (Token *)arena_alloc(new_cap * sizeof(Token));
                    memcpy(new_toks, qtoks, qtcount * sizeof(Token));
                    qtoks = new_toks;
                    qtcap = new_cap;
                }
                qtoks[qtcount].start = query_lower + ws;
                qtoks[qtcount].len = wlen;
                qtcount++;
            }
        }
    }

    /* Query semantic vector */
    SparseVec query_sem;
    compute_sparse_semantic_query(qtoks, qtcount, &query_sem);

    /* Query structural vector - uses original query text for punct/upper/digit */
    double query_struct[7], query_struct_norm[7];
    {
        /* Build a temporary Sentence-like structure for the query */
        int n = qtcount;
        if (n == 0) {
            memset(query_struct, 0, 7 * sizeof(double));
        } else {
            double total_len = 0, total_len_sq = 0, total_vowel_ratio = 0;
            for (int i = 0; i < n; i++) {
                int wlen = qtoks[i].len;
                total_len += wlen;
                total_len_sq += (double)wlen * wlen;
                int vowels = 0;
                const char *w = qtoks[i].start;
                for (int j = 0; j < wlen; j++) {
                    if (char_flags[(unsigned char)w[j]] & CF_VOWEL) vowels++;
                }
                total_vowel_ratio += (double)vowels / wlen;
            }
            double avg_len = total_len / n;
            double variance = total_len_sq / n - avg_len * avg_len;
            double avg_vowel = total_vowel_ratio / n;

            /* Use original query for punct/upper/digit density */
            int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
            for (int i = 0; i < qlen; i++) {
                unsigned char c = (unsigned char)query[i];
                if (!(char_flags[c] & CF_SPACE)) {
                    effective_chars++;
                    if (char_flags[c] & CF_PUNCT) punct_count++;
                    if (char_flags[c] & CF_UPPER) upper_count++;
                    if (char_flags[c] & CF_DIGIT) digit_count++;
                }
            }
            query_struct[0] = avg_len;
            query_struct[1] = variance;
            query_struct[2] = (double)n;
            query_struct[3] = avg_vowel;
            query_struct[4] = effective_chars > 0 ? (double)punct_count / effective_chars : 0;
            query_struct[5] = effective_chars > 0 ? (double)upper_count / effective_chars : 0;
            query_struct[6] = effective_chars > 0 ? (double)digit_count / effective_chars : 0;
        }
    }
    minmax_normalize(query_struct, query_struct_norm);

    /* Score with min-heap for top-K */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) { flush_out(); return 0; }
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    for (int i = 0; i < sentence_count; i++) {
        double s_sem = sparse_cosine(&query_sem, &sentences[i].semantic);
        double s_struct = cosine_similarity_7(query_struct_norm, sentences[i].struct_norm);
        double score = alpha * s_sem + (1.0 - alpha) * s_struct;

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
        const char *s = sentences[idx].orig_text;
        int slen = sentences[idx].orig_len;
        /* skip leading whitespace */
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        /* The original code outputs up to slen (which includes the delimiter position).
         * In the original, doc_orig at that position still has the real character (.?!),
         * and the '\0' check only applies to the working copy. Since doc_orig was never
         * modified, end stays at slen. The delimiter char IS included in output. */
        int end = slen;
        /* However, if the delimiter was '\n', we should NOT output it (the original
         * would have '\0' in its check position from the working doc, but in doc_orig
         * a newline is there - but original code checks s[end-1] == '\0' not newline.
         * Actually the original code's doc_orig never has '\0' inserted, so end = slen always.
         * BUT: the original_len includes the delimiter position itself? Let's check.
         * original_len = i - start + 1 where i is the position of the delimiter.
         * So original_len includes the delimiter character.
         * In doc_orig (never modified), s[slen-1] is the delimiter char (.?!\n).
         * The original code checks: while (end > start && s[end-1] == '\0') end--;
         * Since doc_orig[slen-1] is '.' (not '\0'), end stays = slen, and the '.' is output.
         * For '\n' delimiter: doc_orig[slen-1] = '\n', which is also not '\0', so it's output.
         * But out_str appends '\n', so we'd get double newline...
         * Actually in the original, the sentence text in doc_orig ending with '\n' means
         * the sentence delimiter was a newline. The out_str adds its own '\n'.
         * Let's match exactly: strip trailing newline from sentence content if present. */
        while (end > start && s[end - 1] == '\n') end--;
        if (end > start) {
            out_str(s + start, end - start);
        }
    }
    flush_out();

    /* No cleanup needed - arena + mmap will be reclaimed by OS on exit */
    return 0;
}
