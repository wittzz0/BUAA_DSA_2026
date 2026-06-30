#pragma GCC optimize("O3,unroll-loops,no-stack-protector")
#pragma GCC target("avx2,bmi,bmi2,popcnt,fma")

#define _GNU_SOURCE
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <immintrin.h>

/* ============================================================
 * retriever_v13_vec.c - AVX2 vectorized + branchless + prefetch
 * ============================================================ */

#define HASH_SIZE       131072u
#define HASH_MASK       131071u
#define STOP_HASH_SIZE  2048u
#define STOP_HASH_MASK  2047u
#define ARENA_SIZE      (128 * 1024 * 1024)
#define MAX_QUERY_LEN   10000
#define MAX_SENTENCES   200000

/* ---- Lookup tables ---- */
static unsigned char char_flags[256];
static unsigned char lower_table[256];
#define CF_SPACE    1
#define CF_PUNCT    2
#define CF_UPPER    4
#define CF_DIGIT    8
#define CF_VOWEL    16
#define CF_SEP      32
#define CF_SENT_END 64

static void init_tables(void) {
    for (int i = 0; i < 256; i++) {
        unsigned char f = 0;
        if (i == ' ' || i == '\t' || i == '\n' || i == '\r' || i == '\f' || i == '\v')
            f |= CF_SPACE;
        if ((i >= 33 && i <= 47) || (i >= 58 && i <= 64) ||
            (i >= 91 && i <= 96) || (i >= 123 && i <= 126))
            f |= CF_PUNCT;
        if (i >= 'A' && i <= 'Z') f |= CF_UPPER;
        if (i >= '0' && i <= '9') f |= CF_DIGIT;
        if (i == 'a' || i == 'e' || i == 'i' || i == 'o' || i == 'u')
            f |= CF_VOWEL;
        if (i == '.' || i == '?' || i == '!' || i == '\n')
            f |= CF_SENT_END;
        char_flags[i] = f;
        lower_table[i] = (unsigned char)((i >= 'A' && i <= 'Z') ? i + 32 : i);
    }
    for (int i = 0; i < 256; i++)
        if ((char_flags[i] & CF_SPACE) || ((char_flags[i] & CF_PUNCT) && i != '\''))
            char_flags[i] |= CF_SEP;
}

/* ---- Arena allocator ---- */
static char *arena_ptr;
static void arena_init(void) {
    arena_ptr = (char *)mmap(NULL, ARENA_SIZE, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}
static inline void *arena_alloc(size_t s) {
    s = (s + 31) & ~(size_t)31; /* 32-byte alignment for AVX2 */
    char *p = arena_ptr;
    arena_ptr += s;
    return p;
}

/* ---- Stopword hash table ---- */
static unsigned int stop_hashes[STOP_HASH_SIZE];
static const char *stop_words[STOP_HASH_SIZE];

static inline unsigned int djb2(const char *s, int len) {
    unsigned int h = 5381;
    for (int i = 0; i < len; i++)
        h = ((h << 5) + h) + (unsigned char)s[i];
    return h;
}

static void load_stopwords(void) {
    int fd = open("stopList.txt", O_RDONLY);
    if (fd < 0) return;
    struct stat st;
    fstat(fd, &st);
    if (st.st_size == 0) { close(fd); return; }
    const char *d = (const char *)mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (d == MAP_FAILED) return;
    int i = 0, sz = (int)st.st_size;
    while (i < sz) {
        while (i < sz && (unsigned char)d[i] <= ' ') i++;
        if (i >= sz) break;
        int s = i;
        while (i < sz && (unsigned char)d[i] > ' ') i++;
        int len = i - s;
        unsigned int h = djb2(d + s, len);
        unsigned int idx = h & STOP_HASH_MASK;
        while (stop_words[idx]) idx = (idx + 1) & STOP_HASH_MASK;
        char *w = (char *)arena_alloc(len + 1);
        memcpy(w, d + s, len);
        w[len] = '\0';
        stop_words[idx] = w;
        stop_hashes[idx] = h;
    }
}

static inline int is_stopword(const char *w, int len, unsigned int h) {
    unsigned int idx = h & STOP_HASH_MASK;
    while (stop_words[idx]) {
        if (stop_hashes[idx] == h && stop_words[idx][len] == '\0' &&
            memcmp(stop_words[idx], w, len) == 0)
            return 1;
        idx = (idx + 1) & STOP_HASH_MASK;
    }
    return 0;
}

/* ---- Dictionary ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    int index;
    int len;
} DictEntry;

static DictEntry *dict_table;
static int dict_size = 0;

static void dict_init(void) {
    dict_table = (DictEntry *)mmap(NULL, HASH_SIZE * sizeof(DictEntry),
                                   PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
}

static inline int dict_insert(const char *w, int len, unsigned int h) {
    unsigned int idx = h & HASH_MASK;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, w, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) & HASH_MASK;
    }
    char *nw = (char *)arena_alloc(len + 1);
    memcpy(nw, w, len);
    nw[len] = '\0';
    dict_table[idx].word = nw;
    dict_table[idx].hash = h;
    dict_table[idx].len = len;
    dict_table[idx].index = dict_size;
    return dict_size++;
}

static inline int dict_lookup(const char *w, int len, unsigned int h) {
    unsigned int idx = h & HASH_MASK;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, w, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) & HASH_MASK;
    }
    return -1;
}

/* ---- Inverted index with precomputed weighted_tf ---- */
typedef struct {
    int *sent_ids;
    float *weighted_tfs; /* tf * inv_norm, precomputed */
    int count;
    int cap;
} PostingList;

static PostingList *inv_index;
static int inv_cap = 0;

static void inv_init(int cap) {
    inv_cap = cap;
    inv_index = (PostingList *)arena_alloc(cap * sizeof(PostingList));
    memset(inv_index, 0, cap * sizeof(PostingList));
}

static inline void inv_ensure(int n) {
    if (__builtin_expect(n < inv_cap, 1)) return;
    int nc = inv_cap * 2;
    if (nc <= n) nc = n + 4096;
    PostingList *p = (PostingList *)arena_alloc(nc * sizeof(PostingList));
    memcpy(p, inv_index, inv_cap * sizeof(PostingList));
    memset(p + inv_cap, 0, (nc - inv_cap) * sizeof(PostingList));
    inv_index = p;
    inv_cap = nc;
}

static inline void posting_add(int wi, int si, unsigned short tf) {
    PostingList *pl = &inv_index[wi];
    if (__builtin_expect(pl->count >= pl->cap, 0)) {
        int nc = pl->cap == 0 ? 16 : pl->cap * 2;
        int *ni = (int *)arena_alloc(nc * sizeof(int));
        float *nt = (float *)arena_alloc(nc * sizeof(float));
        if (pl->count > 0) {
            memcpy(ni, pl->sent_ids, pl->count * sizeof(int));
            memcpy(nt, pl->weighted_tfs, pl->count * sizeof(float));
        }
        pl->sent_ids = ni;
        pl->weighted_tfs = nt;
        pl->cap = nc;
    }
    pl->sent_ids[pl->count] = si;
    pl->weighted_tfs[pl->count] = (float)tf; /* will be multiplied by inv_norm later */
    pl->count++;
}

/* ---- Sentence data (minimal, SOA for structural) ---- */
typedef struct {
    const char *orig;
    int orig_len;
    float inv_norm;
} Sentence;

static Sentence *sentences;
static int sentence_count = 0;

/* SOA structural vectors - 7 separate float arrays for vectorization */
static float *sv_arr[7]; /* sv_arr[dim][sentence_idx] */

/* ---- Scoring ---- */
typedef struct { int index; double score; } ScoreEntry;

static inline int heap_less(const ScoreEntry *a, const ScoreEntry *b) {
    return (a->score != b->score) ? (a->score < b->score) : (a->index > b->index);
}

static void heap_down(ScoreEntry *h, int sz, int i) {
    while (1) {
        int s = i, l = 2*i+1, r = 2*i+2;
        if (l < sz && heap_less(&h[l], &h[s])) s = l;
        if (r < sz && heap_less(&h[r], &h[s])) s = r;
        if (s == i) break;
        ScoreEntry t = h[i]; h[i] = h[s]; h[s] = t;
        i = s;
    }
}

static int score_cmp(const void *a, const void *b) {
    const ScoreEntry *sa = (const ScoreEntry *)a;
    const ScoreEntry *sb = (const ScoreEntry *)b;
    if (sb->score > sa->score) return 1;
    if (sb->score < sa->score) return -1;
    return sa->index - sb->index;
}

/* ---- Main ---- */
int main(void) {
    init_tables();
    arena_init();
    load_stopwords();

    /* mmap document */
    int fd = open("document.txt", O_RDONLY);
    if (fd < 0) _exit(1);
    struct stat st;
    fstat(fd, &st);
    long fsize = st.st_size;
    if (fsize == 0) _exit(0);
    const char *doc = (const char *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    close(fd);
    madvise((void *)doc, fsize, MADV_SEQUENTIAL);

    /* Read stdin */
    char query[MAX_QUERY_LEN];
    int qlen;
    double alpha;
    int K;
    {
        char buf[MAX_QUERY_LEN + 128];
        int total = 0, n;
        while ((n = read(STDIN_FILENO, buf + total, sizeof(buf) - total - 1)) > 0) total += n;
        buf[total] = '\0';
        int i = 0;
        qlen = 0;
        while (i < total && buf[i] != '\n') query[qlen++] = buf[i++];
        query[qlen] = '\0';
        if (i < total) i++;
        alpha = strtod(buf + i, NULL);
        while (i < total && buf[i] != '\n') i++;
        if (i < total) i++;
        K = (int)strtol(buf + i, NULL, 10);
    }

    /* Initialize */
    dict_init();
    inv_init(8192);
    sentences = (Sentence *)arena_alloc(MAX_SENTENCES * sizeof(Sentence));

    /* Allocate SOA structural vector arrays (32-byte aligned for AVX2) */
    for (int d = 0; d < 7; d++)
        sv_arr[d] = (float *)arena_alloc(MAX_SENTENCES * sizeof(float));

    /* ---- Split sentences (fast single scan) ---- */
    int *sent_start = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));
    int *sent_len_a = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));
    {
        int start = 0;
        for (int i = 0; i < (int)fsize; i++) {
            if (char_flags[(unsigned char)doc[i]] & CF_SENT_END) {
                sent_start[sentence_count] = start;
                sent_len_a[sentence_count] = i - start + 1;
                sentences[sentence_count].orig = doc + start;
                sentences[sentence_count].orig_len = i - start + 1;
                sentence_count++;
                start = i + 1;
            }
        }
        if (start < (int)fsize) {
            sent_start[sentence_count] = start;
            sent_len_a[sentence_count] = (int)fsize - start;
            sentences[sentence_count].orig = doc + start;
            sentences[sentence_count].orig_len = (int)fsize - start;
            sentence_count++;
        }
    }

    /* ---- Process each sentence ---- */
    int tmp_cap = 512;
    int *tmp_idx = (int *)arena_alloc(tmp_cap * sizeof(int));
    char lbuf[256];

    for (int si = 0; si < sentence_count; si++) {
        const char * restrict text = doc + sent_start[si];
        const int len = sent_len_a[si];

        /* Merged pass: tokenize words AND count structural chars */
        int word_count = 0, idx_count = 0;
        double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;
        int s_punct = 0, s_upper = 0, s_digit = 0, s_eff = 0;

        int i = 0;
        while (i < len) {
            unsigned char c = (unsigned char)text[i];
            unsigned char cf = char_flags[c];

            if (cf & CF_SEP) {
                if (!(cf & CF_SPACE)) {
                    s_eff++;
                    s_punct++;
                }
                i++;
                continue;
            }

            int ws = i;
            unsigned int h = 5381;
            int vowels = 0;

            do {
                unsigned char ch = (unsigned char)text[i];
                unsigned char chf = char_flags[ch];
                unsigned char lc = lower_table[ch];

                s_eff++;
                s_upper += (chf >> 2) & 1;
                s_digit += (chf >> 3) & 1;
                s_punct += (chf >> 1) & 1;

                lbuf[i - ws] = lc;
                h = ((h << 5) + h) + lc;
                vowels += (char_flags[lc] >> 4) & 1;

                i++;
            } while (i < len && !(char_flags[(unsigned char)text[i]] & CF_SEP));

            int wlen = i - ws;
            int blen = wlen < 255 ? wlen : 255;
            lbuf[blen] = '\0';

            if (is_stopword(lbuf, blen, h)) continue;

            total_wlen += blen;
            total_wlen_sq += (double)blen * blen;
            total_vowel_ratio += (double)vowels / blen;
            word_count++;

            int didx = dict_insert(lbuf, blen, h);

            if (__builtin_expect(idx_count >= tmp_cap, 0)) {
                int nc = tmp_cap * 2;
                int *nt = (int *)arena_alloc(nc * sizeof(int));
                memcpy(nt, tmp_idx, idx_count * sizeof(int));
                tmp_idx = nt;
                tmp_cap = nc;
            }
            tmp_idx[idx_count++] = didx;
        }

        /* Structural vector -> SOA float arrays */
        float sv[7];
        if (word_count == 0) {
            for (int j = 0; j < 7; j++) sv[j] = 0.0f;
        } else {
            float avg = (float)(total_wlen / word_count);
            sv[0] = avg;
            sv[1] = (float)(total_wlen_sq / word_count - (double)avg * avg);
            sv[2] = (float)word_count;
            sv[3] = (float)(total_vowel_ratio / word_count);
            sv[4] = s_eff > 0 ? (float)s_punct / s_eff : 0.0f;
            sv[5] = s_eff > 0 ? (float)s_upper / s_eff : 0.0f;
            sv[6] = s_eff > 0 ? (float)s_digit / s_eff : 0.0f;
        }
        float mn = sv[0], mx = sv[0];
        for (int j = 1; j < 7; j++) {
            if (sv[j] < mn) mn = sv[j];
            if (sv[j] > mx) mx = sv[j];
        }
        if (mx == mn) {
            for (int j = 0; j < 7; j++) sv_arr[j][si] = 0.0f;
        } else {
            float ir = 1.0f / (mx - mn);
            for (int j = 0; j < 7; j++)
                sv_arr[j][si] = (sv[j] - mn) * ir;
        }

        /* Inverted index */
        if (idx_count == 0) {
            sentences[si].inv_norm = 0.0f;
        } else {
            /* Insertion sort */
            for (int a = 1; a < idx_count; a++) {
                int key = tmp_idx[a];
                int b = a - 1;
                while (b >= 0 && tmp_idx[b] > key) {
                    tmp_idx[b+1] = tmp_idx[b];
                    b--;
                }
                tmp_idx[b+1] = key;
            }
            float nsq = 0.0f;
            int a = 0;
            while (a < idx_count) {
                int cur = tmp_idx[a], tf = 1;
                a++;
                while (a < idx_count && tmp_idx[a] == cur) { tf++; a++; }
                inv_ensure(cur);
                posting_add(cur, si, (unsigned short)tf);
                nsq += (float)(tf * tf);
            }
            sentences[si].inv_norm = 1.0f / sqrtf(nsq);
        }
    }

    inv_ensure(dict_size);

    /* ---- Precompute weighted_tf = tf * inv_norm in posting lists ---- */
    for (int wi = 0; wi < dict_size; wi++) {
        PostingList *pl = &inv_index[wi];
        for (int p = 0; p < pl->count; p++) {
            pl->weighted_tfs[p] *= sentences[pl->sent_ids[p]].inv_norm;
        }
    }

    /* ---- Process query ---- */
    int q_word_count = 0, q_idx_count = 0;
    double q_twlen = 0, q_twlen_sq = 0, q_tvr = 0;
    {
        int i = 0;
        while (i < qlen) {
            unsigned char c = (unsigned char)query[i];
            if (char_flags[c] & CF_SEP) { i++; continue; }
            int ws = i;
            unsigned int h = 5381;
            int vowels = 0;
            while (i < qlen && !(char_flags[(unsigned char)query[i]] & CF_SEP)) {
                unsigned char lc = lower_table[(unsigned char)query[i]];
                lbuf[i - ws] = lc;
                h = ((h << 5) + h) + lc;
                if (char_flags[lc] & CF_VOWEL) vowels++;
                i++;
            }
            int wlen = i - ws, blen = wlen < 255 ? wlen : 255;
            lbuf[blen] = '\0';
            if (is_stopword(lbuf, blen, h)) continue;
            q_twlen += blen;
            q_twlen_sq += (double)blen * blen;
            q_tvr += (double)vowels / blen;
            q_word_count++;
            int didx = dict_lookup(lbuf, blen, h);
            if (didx >= 0) {
                if (q_idx_count >= tmp_cap) {
                    int nc = tmp_cap * 2;
                    int *nt = (int *)arena_alloc(nc * sizeof(int));
                    memcpy(nt, tmp_idx, q_idx_count * sizeof(int));
                    tmp_idx = nt; tmp_cap = nc;
                }
                tmp_idx[q_idx_count++] = didx;
            }
        }
    }

    /* Query normalized vector */
    int *q_indices = NULL;
    float *q_values = NULL;
    int q_nnz = 0;
    if (q_idx_count > 0) {
        for (int a = 1; a < q_idx_count; a++) {
            int key = tmp_idx[a]; int b = a-1;
            while (b >= 0 && tmp_idx[b] > key) { tmp_idx[b+1]=tmp_idx[b]; b--; }
            tmp_idx[b+1] = key;
        }
        int nnz = 1;
        for (int a = 1; a < q_idx_count; a++)
            if (tmp_idx[a] != tmp_idx[a-1]) nnz++;
        q_indices = (int *)arena_alloc(nnz * sizeof(int));
        q_values = (float *)arena_alloc(nnz * sizeof(float));
        float nsq = 0.0f;
        int k = 0, a = 0;
        while (a < q_idx_count) {
            int cur = tmp_idx[a], tf = 0;
            while (a < q_idx_count && tmp_idx[a] == cur) { tf++; a++; }
            q_indices[k] = cur;
            q_values[k] = (float)tf;
            nsq += (float)(tf * tf);
            k++;
        }
        q_nnz = nnz;
        float inv_n = 1.0f / sqrtf(nsq);
        for (int j = 0; j < q_nnz; j++) q_values[j] *= inv_n;
    }

    /* Query structural */
    float q_sv[7];
    if (q_word_count == 0) {
        memset(q_sv, 0, 7 * sizeof(float));
    } else {
        int qp = 0, qu = 0, qd = 0, qe = 0;
        for (int i = 0; i < qlen; i++) {
            unsigned char c = (unsigned char)query[i];
            unsigned char cf = char_flags[c];
            if (!(cf & CF_SPACE)) {
                qe++;
                if (cf & CF_PUNCT) qp++;
                if (cf & CF_UPPER) qu++;
                if (cf & CF_DIGIT) qd++;
            }
        }
        double avg = q_twlen / q_word_count;
        double sv[7];
        sv[0] = avg;
        sv[1] = q_twlen_sq / q_word_count - avg * avg;
        sv[2] = (double)q_word_count;
        sv[3] = q_tvr / q_word_count;
        sv[4] = qe > 0 ? (double)qp / qe : 0.0;
        sv[5] = qe > 0 ? (double)qu / qe : 0.0;
        sv[6] = qe > 0 ? (double)qd / qe : 0.0;
        double mn = sv[0], mx = sv[0];
        for (int j = 1; j < 7; j++) {
            if (sv[j] < mn) mn = sv[j];
            if (sv[j] > mx) mx = sv[j];
        }
        if (mx == mn) {
            memset(q_sv, 0, 7 * sizeof(float));
        } else {
            double ir = 1.0 / (mx - mn);
            for (int j = 0; j < 7; j++) q_sv[j] = (float)((sv[j] - mn) * ir);
        }
    }

    /* ---- Vectorized structural cosine scores ---- */
    float q_sn2 = 0.0f;
    for (int j = 0; j < 7; j++) q_sn2 += q_sv[j] * q_sv[j];
    float q_sn = sqrtf(q_sn2);

    float *struct_scores = (float *)arena_alloc(sentence_count * sizeof(float));

    if (q_sn == 0.0f) {
        memset(struct_scores, 0, sentence_count * sizeof(float));
    } else {
        /* AVX2 vectorized structural cosine: process 8 sentences at a time */
        __m256 q0 = _mm256_set1_ps(q_sv[0]);
        __m256 q1 = _mm256_set1_ps(q_sv[1]);
        __m256 q2 = _mm256_set1_ps(q_sv[2]);
        __m256 q3 = _mm256_set1_ps(q_sv[3]);
        __m256 q4 = _mm256_set1_ps(q_sv[4]);
        __m256 q5 = _mm256_set1_ps(q_sv[5]);
        __m256 q6 = _mm256_set1_ps(q_sv[6]);
        __m256 v_qsn = _mm256_set1_ps(q_sn);
        __m256 v_zero = _mm256_setzero_ps();

        int i;
        for (i = 0; i + 8 <= sentence_count; i += 8) {
            /* Load 8 values from each dimension */
            __m256 s0 = _mm256_load_ps(&sv_arr[0][i]);
            __m256 s1 = _mm256_load_ps(&sv_arr[1][i]);
            __m256 s2 = _mm256_load_ps(&sv_arr[2][i]);
            __m256 s3 = _mm256_load_ps(&sv_arr[3][i]);
            __m256 s4 = _mm256_load_ps(&sv_arr[4][i]);
            __m256 s5 = _mm256_load_ps(&sv_arr[5][i]);
            __m256 s6 = _mm256_load_ps(&sv_arr[6][i]);

            /* dot = sum(q_j * s_j) */
            __m256 dot = _mm256_mul_ps(q0, s0);
            dot = _mm256_fmadd_ps(q1, s1, dot);
            dot = _mm256_fmadd_ps(q2, s2, dot);
            dot = _mm256_fmadd_ps(q3, s3, dot);
            dot = _mm256_fmadd_ps(q4, s4, dot);
            dot = _mm256_fmadd_ps(q5, s5, dot);
            dot = _mm256_fmadd_ps(q6, s6, dot);

            /* nb = sum(s_j^2) */
            __m256 nb = _mm256_mul_ps(s0, s0);
            nb = _mm256_fmadd_ps(s1, s1, nb);
            nb = _mm256_fmadd_ps(s2, s2, nb);
            nb = _mm256_fmadd_ps(s3, s3, nb);
            nb = _mm256_fmadd_ps(s4, s4, nb);
            nb = _mm256_fmadd_ps(s5, s5, nb);
            nb = _mm256_fmadd_ps(s6, s6, nb);

            /* score = dot / (q_sn * sqrt(nb)), or 0 if nb==0 */
            __m256 snb = _mm256_sqrt_ps(nb);
            __m256 denom = _mm256_mul_ps(v_qsn, snb);
            __m256 result = _mm256_div_ps(dot, denom);

            /* Zero out where nb == 0 */
            __m256 mask = _mm256_cmp_ps(nb, v_zero, _CMP_NEQ_OQ);
            result = _mm256_and_ps(result, mask);

            _mm256_store_ps(&struct_scores[i], result);
        }
        /* Scalar tail */
        for (; i < sentence_count; i++) {
            float dot = 0.0f, nb = 0.0f;
            for (int j = 0; j < 7; j++) {
                dot += q_sv[j] * sv_arr[j][i];
                nb += sv_arr[j][i] * sv_arr[j][i];
            }
            struct_scores[i] = (nb == 0.0f) ? 0.0f : dot / (q_sn * sqrtf(nb));
        }
    }

    /* ---- Semantic scoring with prefetch ---- */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) _exit(0);

    float *sem_acc = (float *)arena_alloc(sentence_count * sizeof(float));
    memset(sem_acc, 0, sentence_count * sizeof(float));

    if (q_nnz > 0) {
        for (int qi = 0; qi < q_nnz; qi++) {
            int widx = q_indices[qi];
            float qv = q_values[qi];
            if (widx >= inv_cap) continue;
            const PostingList *pl = &inv_index[widx];
            const int * restrict sids = pl->sent_ids;
            const float * restrict wtfs = pl->weighted_tfs;
            int cnt = pl->count;

            /* Prefetch-enabled scatter loop */
            int p;
            for (p = 0; p < cnt - 4; p++) {
                __builtin_prefetch(&sem_acc[sids[p + 4]], 1, 1);
                sem_acc[sids[p]] += qv * wtfs[p];
            }
            /* Remainder without prefetch */
            for (; p < cnt; p++) {
                sem_acc[sids[p]] += qv * wtfs[p];
            }
        }
        /* No separate inv_norm pass needed - it's already baked into weighted_tfs */
    }

    /* ---- Scoring + heap ---- */
    float alpha_f = (float)alpha, oma_f = 1.0f - (float)alpha;
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    for (int i = 0; i < sentence_count; i++) {
        double score = (double)alpha_f * (double)sem_acc[i] + (double)oma_f * (double)struct_scores[i];

        if (heap_size < K) {
            heap[heap_size].index = i;
            heap[heap_size].score = score;
            heap_size++;
            int c = heap_size - 1;
            while (c > 0) {
                int p = (c-1)/2;
                if (heap_less(&heap[c], &heap[p])) {
                    ScoreEntry t = heap[c]; heap[c] = heap[p]; heap[p] = t;
                    c = p;
                } else break;
            }
        } else if (score > heap[0].score || (score == heap[0].score && i < heap[0].index)) {
            heap[0].index = i;
            heap[0].score = score;
            heap_down(heap, K, 0);
        }
    }

    qsort(heap, heap_size, sizeof(ScoreEntry), score_cmp);

    /* Output */
    char out_buf[1 << 20];
    int out_pos = 0;
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = sentences[idx].orig;
        int slen = sentences[idx].orig_len;
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        int end = slen;
        while (end > start && s[end-1] == '\n') end--;
        if (end > start) {
            memcpy(out_buf + out_pos, s + start, end - start);
            out_pos += end - start;
            out_buf[out_pos++] = '\n';
        }
    }
    if (out_pos > 0)
        (void)!write(STDOUT_FILENO, out_buf, out_pos);

    _exit(0);
}
