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

/* ============================================================
 * retriever_v22_fixdense.c - Dense TF with arbitrary dict sizes
 * Key optimizations:
 * 1. Dense TF array (static uint16_t[65536]) for O(1) TF accumulation
 *    - Eliminates insertion sort during tokenization
 *    - Falls back to sort-based approach if dict_size > 65536
 * 2. Pre-weighted posting lists (tf * inv_norm baked in)
 * 3. Bulk lowercase with AVX2 auto-vectorization
 * 4. Inverted index scoring (only touches sentences containing query words)
 * 5. Arena allocator, mmap with MAP_POPULATE
 * 6. Large dict hash table (131072 slots) for arbitrary vocab sizes
 * ============================================================ */

#define HASH_SIZE       131072u
#define HASH_MASK       131071u
#define STOP_HASH_SIZE  2048u
#define STOP_HASH_MASK  2047u
#define ARENA_SIZE      (196 * 1024 * 1024)
#define MAX_QUERY_LEN   10000
#define MAX_SENTENCES   65536
#define DENSE_TF_LIMIT  65536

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
    s = (s + 7) & ~(size_t)7;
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

/* ---- Dictionary (large hash for arbitrary vocab sizes) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    int index;
    int len;
} DictEntry;

static DictEntry dict_table[HASH_SIZE];
static int dict_size = 0;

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

/* ---- Inverted index with pre-weighted TF ---- */
typedef struct {
    unsigned short *sent_ids;
    float *weighted_tfs;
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
    if (nc <= n) nc = n + 1024;
    PostingList *p = (PostingList *)arena_alloc(nc * sizeof(PostingList));
    memcpy(p, inv_index, inv_cap * sizeof(PostingList));
    memset(p + inv_cap, 0, (nc - inv_cap) * sizeof(PostingList));
    inv_index = p;
    inv_cap = nc;
}

static inline void posting_add(int wi, unsigned short si, float wtf) {
    PostingList *pl = &inv_index[wi];
    if (__builtin_expect(pl->count >= pl->cap, 0)) {
        int nc = pl->cap == 0 ? 64 : pl->cap * 2;
        unsigned short *ni = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
        float *nt = (float *)arena_alloc(nc * sizeof(float));
        if (pl->count > 0) {
            memcpy(ni, pl->sent_ids, pl->count * sizeof(unsigned short));
            memcpy(nt, pl->weighted_tfs, pl->count * sizeof(float));
        }
        pl->sent_ids = ni;
        pl->weighted_tfs = nt;
        pl->cap = nc;
    }
    pl->sent_ids[pl->count] = si;
    pl->weighted_tfs[pl->count] = wtf;
    pl->count++;
}

/* ---- Sentence data ---- */
typedef struct {
    const char *orig;
    int orig_len;
    double struct_vec[7];
} Sentence;

static Sentence *sentences;
static int sentence_count = 0;

/* ---- Dense TF array (BSS, zero-initialized) ---- */
static unsigned short tf_dense[DENSE_TF_LIMIT];

/* Track which indices were used so we can zero only those */
static int tf_used[DENSE_TF_LIMIT];
static int tf_used_count = 0;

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

    /* ---- Bulk lowercase the entire document ---- */
    char *lower_doc = (char *)arena_alloc(fsize);
    {
        const unsigned char * restrict src = (const unsigned char *)doc;
        unsigned char * restrict dst = (unsigned char *)lower_doc;
        for (long i = 0; i < fsize; i++)
            dst[i] = lower_table[src[i]];
    }

    /* Initialize */
    inv_init(1024);
    sentences = (Sentence *)arena_alloc(MAX_SENTENCES * sizeof(Sentence));

    /* Per-sentence TF data stored in flat arena */
    typedef struct {
        int nnz;
        float inv_norm;
    } SentTFInfo;
    SentTFInfo *sent_info = (SentTFInfo *)arena_alloc(MAX_SENTENCES * sizeof(SentTFInfo));

    int total_postings = 0;
    int posting_data_cap = 512 * 1024;
    int *pd_word = (int *)arena_alloc(posting_data_cap * sizeof(int));
    unsigned short *pd_tf = (unsigned short *)arena_alloc(posting_data_cap * sizeof(unsigned short));
    int *pd_sent_start = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));

    /* tmp_idx for fallback sort mode */
    int tmp_cap = 1024;
    int *tmp_idx = (int *)arena_alloc(tmp_cap * sizeof(int));

    int sent_start_pos = 0;

    for (long pos = 0; pos < fsize; pos++) {
        if (!(char_flags[(unsigned char)doc[pos]] & CF_SENT_END))
            continue;

        /* Found sentence boundary */
        const int s_start = sent_start_pos;
        const int s_len = (int)(pos - sent_start_pos + 1);
        sent_start_pos = (int)pos + 1;

        if (sentence_count >= MAX_SENTENCES) continue;
        const int si = sentence_count++;

        sentences[si].orig = doc + s_start;
        sentences[si].orig_len = s_len;

        /* Tokenize using dense TF array */
        const char * restrict ltext = lower_doc + s_start;
        const char * restrict otext = doc + s_start;
        const int len = s_len;

        int word_count = 0;
        double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;
        int s_punct = 0, s_upper = 0, s_digit = 0, s_eff = 0;

        int use_dense = (dict_size <= DENSE_TF_LIMIT);
        tf_used_count = 0;
        int idx_count = 0;

        int i = 0;
        while (i < len) {
            unsigned char c = (unsigned char)otext[i];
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
                unsigned char och = (unsigned char)otext[i];
                unsigned char ochf = char_flags[och];
                unsigned char lc = (unsigned char)ltext[i];

                s_eff++;
                s_upper += (ochf >> 2) & 1;
                s_digit += (ochf >> 3) & 1;
                s_punct += (ochf >> 1) & 1;

                h = ((h << 5) + h) + lc;
                vowels += (char_flags[lc] >> 4) & 1;

                i++;
            } while (i < len && !(char_flags[(unsigned char)otext[i]] & CF_SEP));

            int wlen = i - ws;
            int blen = wlen < 255 ? wlen : 255;

            if (is_stopword(ltext + ws, blen, h)) continue;

            total_wlen += blen;
            total_wlen_sq += (double)blen * blen;
            total_vowel_ratio += (double)vowels / blen;
            word_count++;

            int didx = dict_insert(ltext + ws, blen, h);

            if (use_dense && didx < DENSE_TF_LIMIT) {
                if (tf_dense[didx] == 0) {
                    tf_used[tf_used_count++] = didx;
                }
                tf_dense[didx]++;
            } else {
                /* Fallback or overflow */
                if (use_dense && didx >= DENSE_TF_LIMIT) {
                    /* Flush dense to tmp_idx */
                    for (int t = 0; t < tf_used_count; t++) {
                        int wi = tf_used[t];
                        int tf = tf_dense[wi];
                        for (int r = 0; r < tf; r++) {
                            if (__builtin_expect(idx_count >= tmp_cap, 0)) {
                                int nc = tmp_cap * 2;
                                int *nt = (int *)arena_alloc(nc * sizeof(int));
                                memcpy(nt, tmp_idx, idx_count * sizeof(int));
                                tmp_idx = nt;
                                tmp_cap = nc;
                            }
                            tmp_idx[idx_count++] = wi;
                        }
                        tf_dense[wi] = 0;
                    }
                    tf_used_count = 0;
                    use_dense = 0;
                }
                if (__builtin_expect(idx_count >= tmp_cap, 0)) {
                    int nc = tmp_cap * 2;
                    int *nt = (int *)arena_alloc(nc * sizeof(int));
                    memcpy(nt, tmp_idx, idx_count * sizeof(int));
                    tmp_idx = nt;
                    tmp_cap = nc;
                }
                tmp_idx[idx_count++] = didx;
            }
        }

        /* Structural vector */
        double sv[7];
        if (word_count == 0) {
            memset(sv, 0, 7 * sizeof(double));
        } else {
            double avg = total_wlen / word_count;
            sv[0] = avg;
            sv[1] = total_wlen_sq / word_count - avg * avg;
            sv[2] = (double)word_count;
            sv[3] = total_vowel_ratio / word_count;
            sv[4] = s_eff > 0 ? (double)s_punct / s_eff : 0.0;
            sv[5] = s_eff > 0 ? (double)s_upper / s_eff : 0.0;
            sv[6] = s_eff > 0 ? (double)s_digit / s_eff : 0.0;
        }
        double mn = sv[0], mx = sv[0];
        for (int j = 1; j < 7; j++) {
            if (sv[j] < mn) mn = sv[j];
            if (sv[j] > mx) mx = sv[j];
        }
        if (mx == mn) {
            memset(sentences[si].struct_vec, 0, 7 * sizeof(double));
        } else {
            double ir = 1.0 / (mx - mn);
            for (int j = 0; j < 7; j++)
                sentences[si].struct_vec[j] = (sv[j] - mn) * ir;
        }

        /* Build TF entries */
        pd_sent_start[si] = total_postings;

        if (use_dense && tf_used_count > 0) {
            /* Dense mode */
            float nsq = 0.0f;
            int nnz = 0;

            /* Ensure posting data capacity */
            if (__builtin_expect(total_postings + tf_used_count >= posting_data_cap, 0)) {
                int nc = posting_data_cap * 2;
                while (nc <= total_postings + tf_used_count) nc *= 2;
                int *nw = (int *)arena_alloc(nc * sizeof(int));
                unsigned short *nt = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
                memcpy(nw, pd_word, total_postings * sizeof(int));
                memcpy(nt, pd_tf, total_postings * sizeof(unsigned short));
                pd_word = nw;
                pd_tf = nt;
                posting_data_cap = nc;
            }

            for (int t = 0; t < tf_used_count; t++) {
                int wi = tf_used[t];
                int tf = tf_dense[wi];
                pd_word[total_postings + nnz] = wi;
                pd_tf[total_postings + nnz] = (unsigned short)tf;
                nsq += (float)(tf * tf);
                nnz++;
                tf_dense[wi] = 0;
            }
            tf_used_count = 0;
            sent_info[si].nnz = nnz;
            sent_info[si].inv_norm = 1.0f / sqrtf(nsq);
            total_postings += nnz;
        } else if (!use_dense && idx_count > 0) {
            /* Sort-based fallback */
            for (int a = 1; a < idx_count; a++) {
                int key = tmp_idx[a];
                int b = a - 1;
                while (b >= 0 && tmp_idx[b] > key) {
                    tmp_idx[b+1] = tmp_idx[b];
                    b--;
                }
                tmp_idx[b+1] = key;
            }

            /* Count unique entries first for capacity check */
            int nnz_est = 1;
            for (int a = 1; a < idx_count; a++)
                if (tmp_idx[a] != tmp_idx[a-1]) nnz_est++;

            if (__builtin_expect(total_postings + nnz_est >= posting_data_cap, 0)) {
                int nc = posting_data_cap * 2;
                while (nc <= total_postings + nnz_est) nc *= 2;
                int *nw = (int *)arena_alloc(nc * sizeof(int));
                unsigned short *nt = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
                memcpy(nw, pd_word, total_postings * sizeof(int));
                memcpy(nt, pd_tf, total_postings * sizeof(unsigned short));
                pd_word = nw;
                pd_tf = nt;
                posting_data_cap = nc;
            }

            float nsq = 0.0f;
            int nnz = 0;
            int a = 0;
            while (a < idx_count) {
                int cur = tmp_idx[a], tf = 1;
                a++;
                while (a < idx_count && tmp_idx[a] == cur) { tf++; a++; }
                pd_word[total_postings + nnz] = cur;
                pd_tf[total_postings + nnz] = (unsigned short)tf;
                nsq += (float)(tf * tf);
                nnz++;
            }
            sent_info[si].nnz = nnz;
            sent_info[si].inv_norm = 1.0f / sqrtf(nsq);
            total_postings += nnz;
        } else {
            sent_info[si].nnz = 0;
            sent_info[si].inv_norm = 0.0f;
        }
    }

    /* Handle trailing text without sentence-end */
    if (sent_start_pos < (int)fsize && sentence_count < MAX_SENTENCES) {
        const int s_start = sent_start_pos;
        const int s_len = (int)fsize - sent_start_pos;
        const int si = sentence_count++;

        sentences[si].orig = doc + s_start;
        sentences[si].orig_len = s_len;

        const char * restrict ltext = lower_doc + s_start;
        const char * restrict otext = doc + s_start;
        const int len = s_len;

        int word_count = 0;
        double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;
        int s_punct = 0, s_upper = 0, s_digit = 0, s_eff = 0;

        int use_dense = (dict_size <= DENSE_TF_LIMIT);
        tf_used_count = 0;
        int idx_count = 0;

        int i = 0;
        while (i < len) {
            unsigned char c = (unsigned char)otext[i];
            unsigned char cf = char_flags[c];
            if (cf & CF_SEP) {
                if (!(cf & CF_SPACE)) { s_eff++; s_punct++; }
                i++;
                continue;
            }
            int ws = i;
            unsigned int h = 5381;
            int vowels = 0;
            do {
                unsigned char och = (unsigned char)otext[i];
                unsigned char ochf = char_flags[och];
                unsigned char lc = (unsigned char)ltext[i];
                s_eff++;
                s_upper += (ochf >> 2) & 1;
                s_digit += (ochf >> 3) & 1;
                s_punct += (ochf >> 1) & 1;
                h = ((h << 5) + h) + lc;
                vowels += (char_flags[lc] >> 4) & 1;
                i++;
            } while (i < len && !(char_flags[(unsigned char)otext[i]] & CF_SEP));
            int wlen = i - ws;
            int blen = wlen < 255 ? wlen : 255;
            if (is_stopword(ltext + ws, blen, h)) continue;
            total_wlen += blen;
            total_wlen_sq += (double)blen * blen;
            total_vowel_ratio += (double)vowels / blen;
            word_count++;
            int didx = dict_insert(ltext + ws, blen, h);

            if (use_dense && didx < DENSE_TF_LIMIT) {
                if (tf_dense[didx] == 0) {
                    tf_used[tf_used_count++] = didx;
                }
                tf_dense[didx]++;
            } else {
                if (use_dense && didx >= DENSE_TF_LIMIT) {
                    for (int t = 0; t < tf_used_count; t++) {
                        int wi2 = tf_used[t];
                        int tf2 = tf_dense[wi2];
                        for (int r = 0; r < tf2; r++) {
                            if (__builtin_expect(idx_count >= tmp_cap, 0)) {
                                int nc = tmp_cap * 2;
                                int *nt = (int *)arena_alloc(nc * sizeof(int));
                                memcpy(nt, tmp_idx, idx_count * sizeof(int));
                                tmp_idx = nt; tmp_cap = nc;
                            }
                            tmp_idx[idx_count++] = wi2;
                        }
                        tf_dense[wi2] = 0;
                    }
                    tf_used_count = 0;
                    use_dense = 0;
                }
                if (__builtin_expect(idx_count >= tmp_cap, 0)) {
                    int nc = tmp_cap * 2;
                    int *nt = (int *)arena_alloc(nc * sizeof(int));
                    memcpy(nt, tmp_idx, idx_count * sizeof(int));
                    tmp_idx = nt; tmp_cap = nc;
                }
                tmp_idx[idx_count++] = didx;
            }
        }

        double sv[7];
        if (word_count == 0) memset(sv, 0, 7 * sizeof(double));
        else {
            double avg = total_wlen / word_count;
            sv[0] = avg;
            sv[1] = total_wlen_sq / word_count - avg * avg;
            sv[2] = (double)word_count;
            sv[3] = total_vowel_ratio / word_count;
            sv[4] = s_eff > 0 ? (double)s_punct / s_eff : 0.0;
            sv[5] = s_eff > 0 ? (double)s_upper / s_eff : 0.0;
            sv[6] = s_eff > 0 ? (double)s_digit / s_eff : 0.0;
        }
        double mn = sv[0], mx = sv[0];
        for (int j = 1; j < 7; j++) {
            if (sv[j] < mn) mn = sv[j];
            if (sv[j] > mx) mx = sv[j];
        }
        if (mx == mn) memset(sentences[si].struct_vec, 0, 7 * sizeof(double));
        else {
            double ir = 1.0 / (mx - mn);
            for (int j = 0; j < 7; j++)
                sentences[si].struct_vec[j] = (sv[j] - mn) * ir;
        }

        pd_sent_start[si] = total_postings;
        if (use_dense && tf_used_count > 0) {
            if (__builtin_expect(total_postings + tf_used_count >= posting_data_cap, 0)) {
                int nc = posting_data_cap * 2;
                while (nc <= total_postings + tf_used_count) nc *= 2;
                int *nw = (int *)arena_alloc(nc * sizeof(int));
                unsigned short *nt = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
                memcpy(nw, pd_word, total_postings * sizeof(int));
                memcpy(nt, pd_tf, total_postings * sizeof(unsigned short));
                pd_word = nw; pd_tf = nt; posting_data_cap = nc;
            }
            float nsq = 0.0f;
            int nnz = 0;
            for (int t = 0; t < tf_used_count; t++) {
                int wi = tf_used[t];
                int tf = tf_dense[wi];
                pd_word[total_postings + nnz] = wi;
                pd_tf[total_postings + nnz] = (unsigned short)tf;
                nsq += (float)(tf * tf);
                nnz++;
                tf_dense[wi] = 0;
            }
            tf_used_count = 0;
            sent_info[si].nnz = nnz;
            sent_info[si].inv_norm = 1.0f / sqrtf(nsq);
            total_postings += nnz;
        } else if (!use_dense && idx_count > 0) {
            for (int a = 1; a < idx_count; a++) {
                int key = tmp_idx[a]; int b = a-1;
                while (b >= 0 && tmp_idx[b] > key) { tmp_idx[b+1]=tmp_idx[b]; b--; }
                tmp_idx[b+1] = key;
            }
            int nnz_est = 1;
            for (int a = 1; a < idx_count; a++)
                if (tmp_idx[a] != tmp_idx[a-1]) nnz_est++;
            if (__builtin_expect(total_postings + nnz_est >= posting_data_cap, 0)) {
                int nc = posting_data_cap * 2;
                while (nc <= total_postings + nnz_est) nc *= 2;
                int *nw = (int *)arena_alloc(nc * sizeof(int));
                unsigned short *nt = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
                memcpy(nw, pd_word, total_postings * sizeof(int));
                memcpy(nt, pd_tf, total_postings * sizeof(unsigned short));
                pd_word = nw; pd_tf = nt; posting_data_cap = nc;
            }
            float nsq = 0.0f;
            int nnz = 0, a = 0;
            while (a < idx_count) {
                int cur = tmp_idx[a], tf = 1; a++;
                while (a < idx_count && tmp_idx[a] == cur) { tf++; a++; }
                pd_word[total_postings + nnz] = cur;
                pd_tf[total_postings + nnz] = (unsigned short)tf;
                nsq += (float)(tf * tf);
                nnz++;
            }
            sent_info[si].nnz = nnz;
            sent_info[si].inv_norm = 1.0f / sqrtf(nsq);
            total_postings += nnz;
        } else {
            sent_info[si].nnz = 0;
            sent_info[si].inv_norm = 0.0f;
        }
    }

    /* ---- Phase 2: Build inverted index with pre-weighted TFs ---- */
    inv_ensure(dict_size);

    for (int s = 0; s < sentence_count; s++) {
        int nnz = sent_info[s].nnz;
        if (nnz == 0) continue;
        float inv_norm = sent_info[s].inv_norm;
        int base = pd_sent_start[s];
        unsigned short sid = (unsigned short)s;
        for (int k = 0; k < nnz; k++) {
            posting_add(pd_word[base + k], sid, (float)pd_tf[base + k] * inv_norm);
        }
    }

    /* ---- Process query ---- */
    int q_word_count = 0, q_idx_count = 0;
    double q_twlen = 0, q_twlen_sq = 0, q_tvr = 0;
    char lbuf[256];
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
    double q_struct_norm[7];
    if (q_word_count == 0) {
        memset(q_struct_norm, 0, 7 * sizeof(double));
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
        if (mx == mn) memset(q_struct_norm, 0, 7 * sizeof(double));
        else {
            double ir = 1.0 / (mx - mn);
            for (int j = 0; j < 7; j++) q_struct_norm[j] = (sv[j] - mn) * ir;
        }
    }

    /* Structural cosine scores */
    double q_sn2 = 0.0;
    for (int j = 0; j < 7; j++) q_sn2 += q_struct_norm[j] * q_struct_norm[j];
    double q_sn = sqrt(q_sn2);

    double *struct_scores = (double *)arena_alloc(sentence_count * sizeof(double));
    if (q_sn == 0.0) {
        memset(struct_scores, 0, sentence_count * sizeof(double));
    } else {
        for (int i = 0; i < sentence_count; i++) {
            const double *sv = sentences[i].struct_vec;
            double dot = 0.0, nb = 0.0;
            for (int j = 0; j < 7; j++) {
                dot += q_struct_norm[j] * sv[j];
                nb += sv[j] * sv[j];
            }
            struct_scores[i] = (nb == 0.0) ? 0.0 : dot / (q_sn * sqrt(nb));
        }
    }

    /* ---- Semantic scoring ---- */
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
            const unsigned short * restrict sids = pl->sent_ids;
            const float * restrict wtfs = pl->weighted_tfs;
            int cnt = pl->count;
            for (int p = 0; p < cnt; p++)
                sem_acc[sids[p]] += qv * wtfs[p];
        }
    }

    /* Scoring + heap */
    double alpha_d = alpha, oma_d = 1.0 - alpha;
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    for (int i = 0; i < sentence_count; i++) {
        double score = alpha_d * (double)sem_acc[i] + oma_d * struct_scores[i];
        if (heap_size < K) {
            heap[heap_size].index = i;
            heap[heap_size].score = score;
            heap_size++;
            int c = heap_size - 1;
            while (c > 0) {
                int p2 = (c-1)/2;
                if (heap_less(&heap[c], &heap[p2])) {
                    ScoreEntry t = heap[c]; heap[c] = heap[p2]; heap[p2] = t;
                    c = p2;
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
