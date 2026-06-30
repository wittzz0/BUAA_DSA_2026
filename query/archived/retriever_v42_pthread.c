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
#include <pthread.h>

/* ============================================================
 * retriever_v42_pthread.c - Two-phase parallel processing
 * Phase 1 (serial): Split sentences + tokenize + dict + structural + store indices
 * Phase 2 (parallel): Sort indices + build posting lists (per-thread local, then merge)
 * ============================================================ */

#define HASH_SIZE       131072u
#define HASH_MASK       131071u
#define STOP_HASH_SIZE  2048u
#define STOP_HASH_MASK  2047u
#define ARENA_SIZE      (128 * 1024 * 1024)
#define MAX_QUERY_LEN   10000
#define MAX_SENTENCES   200000
#define NUM_THREADS     2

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

/* Per-thread arenas for Phase 2 */
static char *thread_arena_ptr[NUM_THREADS];
#define THREAD_ARENA_SIZE (32 * 1024 * 1024)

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

static inline void *thread_arena_alloc(int tid, size_t s) {
    s = (s + 7) & ~(size_t)7;
    char *p = thread_arena_ptr[tid];
    thread_arena_ptr[tid] += s;
    return p;
}

static void thread_arenas_init(void) {
    for (int t = 0; t < NUM_THREADS; t++) {
        thread_arena_ptr[t] = (char *)mmap(NULL, THREAD_ARENA_SIZE,
                                           PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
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

/* ---- Inverted index ---- */
typedef struct {
    int *sent_ids;
    unsigned short *tfs;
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
        unsigned short *nt = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
        if (pl->count > 0) {
            memcpy(ni, pl->sent_ids, pl->count * sizeof(int));
            memcpy(nt, pl->tfs, pl->count * sizeof(unsigned short));
        }
        pl->sent_ids = ni;
        pl->tfs = nt;
        pl->cap = nc;
    }
    pl->sent_ids[pl->count] = si;
    pl->tfs[pl->count] = tf;
    pl->count++;
}

/* ---- Sentence data ---- */
typedef struct {
    const char *orig;
    int orig_len;
    float inv_norm;
    float struct_vec[7];
    float inv_struct_norm;
} Sentence;

static Sentence *sentences;
static int sentence_count = 0;

/* ---- Per-sentence word index storage ---- */
typedef struct {
    int *indices;
    int count;
} SentWordList;

static SentWordList *sent_words;

/* ---- Thread work for Phase 2: sort + build local posting lists ---- */
typedef struct {
    int tid;
    int start_sent;
    int end_sent;
    PostingList *local_inv;
    int local_inv_cap;
} ThreadWork;

static void *phase2_worker(void *arg) {
    ThreadWork *tw = (ThreadWork *)arg;
    int tid = tw->tid;
    int local_inv_cap = tw->local_inv_cap;
    PostingList *local_inv = (PostingList *)thread_arena_alloc(tid, local_inv_cap * sizeof(PostingList));
    memset(local_inv, 0, local_inv_cap * sizeof(PostingList));
    tw->local_inv = local_inv;
    tw->local_inv_cap = local_inv_cap;

    for (int si = tw->start_sent; si < tw->end_sent; si++) {
        int idx_count = sent_words[si].count;
        int *tmp_idx = sent_words[si].indices;

        if (idx_count == 0) {
            sentences[si].inv_norm = 0.0f;
            continue;
        }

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

            /* Add to local posting list */
            if (__builtin_expect(cur >= local_inv_cap, 0)) {
                int nc = local_inv_cap * 2;
                if (nc <= cur) nc = cur + 4096;
                PostingList *np = (PostingList *)thread_arena_alloc(tid, nc * sizeof(PostingList));
                memcpy(np, local_inv, local_inv_cap * sizeof(PostingList));
                memset(np + local_inv_cap, 0, (nc - local_inv_cap) * sizeof(PostingList));
                local_inv = np;
                local_inv_cap = nc;
                tw->local_inv = local_inv;
                tw->local_inv_cap = local_inv_cap;
            }
            PostingList *pl = &local_inv[cur];
            if (__builtin_expect(pl->count >= pl->cap, 0)) {
                int nc = pl->cap == 0 ? 16 : pl->cap * 2;
                int *ni = (int *)thread_arena_alloc(tid, nc * sizeof(int));
                unsigned short *nt = (unsigned short *)thread_arena_alloc(tid, nc * sizeof(unsigned short));
                if (pl->count > 0) {
                    memcpy(ni, pl->sent_ids, pl->count * sizeof(int));
                    memcpy(nt, pl->tfs, pl->count * sizeof(unsigned short));
                }
                pl->sent_ids = ni;
                pl->tfs = nt;
                pl->cap = nc;
            }
            pl->sent_ids[pl->count] = si;
            pl->tfs[pl->count] = (unsigned short)tf;
            pl->count++;

            nsq += (float)(tf * tf);
        }
        sentences[si].inv_norm = 1.0f / sqrtf(nsq);
    }

    return NULL;
}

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
    sent_words = (SentWordList *)arena_alloc(MAX_SENTENCES * sizeof(SentWordList));

    /* ==== PHASE 1 (serial): Split + tokenize + dict + structural + store indices ==== */
    {
        int tmp_cap = 512;
        int *tmp_idx = (int *)arena_alloc(tmp_cap * sizeof(int));
        char lbuf[256];

        int start = 0;
        for (int pos = 0; pos < (int)fsize; pos++) {
            if (!(char_flags[(unsigned char)doc[pos]] & CF_SENT_END))
                continue;

            /* Process sentence [start, pos] */
            int si = sentence_count++;
            const char *text = doc + start;
            int len = pos - start + 1;
            sentences[si].orig = text;
            sentences[si].orig_len = len;

            /* Merged pass: tokenize + structural + dict */
            int word_count = 0, idx_count = 0;
            double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;
            int s_punct = 0, s_upper = 0, s_digit = 0, s_eff = 0;

            int i = 0;
            while (i < len) {
                unsigned char c = (unsigned char)text[i];
                unsigned char cf = char_flags[c];

                if (cf & CF_SEP) {
                    if (!(cf & CF_SPACE)) { s_eff++; s_punct++; }
                    i++;
                    continue;
                }

                /* Word start */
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

            /* Structural vector */
            float sv[7];
            if (word_count == 0) {
                memset(sv, 0, 7 * sizeof(float));
            } else {
                double avg = total_wlen / word_count;
                sv[0] = (float)avg;
                sv[1] = (float)(total_wlen_sq / word_count - avg * avg);
                sv[2] = (float)word_count;
                sv[3] = (float)(total_vowel_ratio / word_count);
                sv[4] = s_eff > 0 ? (float)((double)s_punct / s_eff) : 0.0f;
                sv[5] = s_eff > 0 ? (float)((double)s_upper / s_eff) : 0.0f;
                sv[6] = s_eff > 0 ? (float)((double)s_digit / s_eff) : 0.0f;
            }
            float mn = sv[0], mx = sv[0];
            for (int j = 1; j < 7; j++) {
                if (sv[j] < mn) mn = sv[j];
                if (sv[j] > mx) mx = sv[j];
            }
            if (mx == mn) {
                memset(sentences[si].struct_vec, 0, 7 * sizeof(float));
                sentences[si].inv_struct_norm = 0.0f;
            } else {
                float ir = 1.0f / (mx - mn);
                float norm_sq = 0.0f;
                for (int j = 0; j < 7; j++) {
                    float v = (sv[j] - mn) * ir;
                    sentences[si].struct_vec[j] = v;
                    norm_sq += v * v;
                }
                sentences[si].inv_struct_norm = 1.0f / sqrtf(norm_sq);
            }

            /* Store word indices for Phase 2 */
            if (idx_count > 0) {
                int *stored = (int *)arena_alloc(idx_count * sizeof(int));
                memcpy(stored, tmp_idx, idx_count * sizeof(int));
                sent_words[si].indices = stored;
                sent_words[si].count = idx_count;
            } else {
                sent_words[si].indices = NULL;
                sent_words[si].count = 0;
            }

            start = pos + 1;
        }

        /* Handle trailing text without sentence terminator */
        if (start < (int)fsize) {
            int si = sentence_count++;
            const char *text = doc + start;
            int len = (int)fsize - start;
            sentences[si].orig = text;
            sentences[si].orig_len = len;

            int word_count = 0, idx_count = 0;
            double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;
            int s_punct = 0, s_upper = 0, s_digit = 0, s_eff = 0;

            int i = 0;
            while (i < len) {
                unsigned char c = (unsigned char)text[i];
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

                int wlen = i - ws, blen = wlen < 255 ? wlen : 255;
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
                    tmp_idx = nt; tmp_cap = nc;
                }
                tmp_idx[idx_count++] = didx;
            }

            float sv[7];
            if (word_count == 0) {
                memset(sv, 0, 7 * sizeof(float));
            } else {
                double avg = total_wlen / word_count;
                sv[0] = (float)avg;
                sv[1] = (float)(total_wlen_sq / word_count - avg * avg);
                sv[2] = (float)word_count;
                sv[3] = (float)(total_vowel_ratio / word_count);
                sv[4] = s_eff > 0 ? (float)((double)s_punct / s_eff) : 0.0f;
                sv[5] = s_eff > 0 ? (float)((double)s_upper / s_eff) : 0.0f;
                sv[6] = s_eff > 0 ? (float)((double)s_digit / s_eff) : 0.0f;
            }
            float mn = sv[0], mx = sv[0];
            for (int j = 1; j < 7; j++) {
                if (sv[j] < mn) mn = sv[j];
                if (sv[j] > mx) mx = sv[j];
            }
            if (mx == mn) {
                memset(sentences[si].struct_vec, 0, 7 * sizeof(float));
                sentences[si].inv_struct_norm = 0.0f;
            } else {
                float ir = 1.0f / (mx - mn);
                float norm_sq = 0.0f;
                for (int j = 0; j < 7; j++) {
                    float v = (sv[j] - mn) * ir;
                    sentences[si].struct_vec[j] = v;
                    norm_sq += v * v;
                }
                sentences[si].inv_struct_norm = 1.0f / sqrtf(norm_sq);
            }

            if (idx_count > 0) {
                int *stored = (int *)arena_alloc(idx_count * sizeof(int));
                memcpy(stored, tmp_idx, idx_count * sizeof(int));
                sent_words[si].indices = stored;
                sent_words[si].count = idx_count;
            } else {
                sent_words[si].indices = NULL;
                sent_words[si].count = 0;
            }
        }
    }

    inv_ensure(dict_size);

    /* ==== PHASE 2 (parallel): Sort + build posting lists ==== */
    thread_arenas_init();

    ThreadWork tw[NUM_THREADS];
    pthread_t threads[NUM_THREADS];
    int per_thread = sentence_count / NUM_THREADS;

    for (int t = 0; t < NUM_THREADS; t++) {
        tw[t].tid = t;
        tw[t].start_sent = t * per_thread;
        tw[t].end_sent = (t == NUM_THREADS - 1) ? sentence_count : (t + 1) * per_thread;
        tw[t].local_inv = NULL;
        tw[t].local_inv_cap = dict_size + 64;
    }

    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_create(&threads[t], NULL, phase2_worker, &tw[t]);
    }
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    /* ==== Merge local posting lists into global inv_index ==== */
    for (int t = 0; t < NUM_THREADS; t++) {
        PostingList *local_inv = tw[t].local_inv;
        int local_cap = tw[t].local_inv_cap;
        int lim = local_cap < dict_size ? local_cap : dict_size;
        for (int w = 0; w < lim; w++) {
            if (local_inv[w].count == 0) continue;
            PostingList *gl = &inv_index[w];
            int need = gl->count + local_inv[w].count;
            if (need > gl->cap) {
                int nc = gl->cap == 0 ? 16 : gl->cap;
                while (nc < need) nc *= 2;
                int *ni = (int *)arena_alloc(nc * sizeof(int));
                unsigned short *nt = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
                if (gl->count > 0) {
                    memcpy(ni, gl->sent_ids, gl->count * sizeof(int));
                    memcpy(nt, gl->tfs, gl->count * sizeof(unsigned short));
                }
                gl->sent_ids = ni;
                gl->tfs = nt;
                gl->cap = nc;
            }
            memcpy(gl->sent_ids + gl->count, local_inv[w].sent_ids, local_inv[w].count * sizeof(int));
            memcpy(gl->tfs + gl->count, local_inv[w].tfs, local_inv[w].count * sizeof(unsigned short));
            gl->count += local_inv[w].count;
        }
    }

    /* ---- Process query ---- */
    int q_word_count = 0, q_idx_count = 0;
    double q_twlen = 0, q_twlen_sq = 0, q_tvr = 0;
    int tmp_cap = 512;
    int *tmp_idx = (int *)arena_alloc(tmp_cap * sizeof(int));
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

    /* Query structural vector */
    float q_struct[7];
    float q_inv_struct_norm = 0.0f;
    if (q_word_count == 0) {
        memset(q_struct, 0, 7 * sizeof(float));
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
        float sv[7];
        sv[0] = (float)avg;
        sv[1] = (float)(q_twlen_sq / q_word_count - avg * avg);
        sv[2] = (float)q_word_count;
        sv[3] = (float)(q_tvr / q_word_count);
        sv[4] = qe > 0 ? (float)((double)qp / qe) : 0.0f;
        sv[5] = qe > 0 ? (float)((double)qu / qe) : 0.0f;
        sv[6] = qe > 0 ? (float)((double)qd / qe) : 0.0f;
        float mn2 = sv[0], mx2 = sv[0];
        for (int j = 1; j < 7; j++) {
            if (sv[j] < mn2) mn2 = sv[j];
            if (sv[j] > mx2) mx2 = sv[j];
        }
        if (mx2 == mn2) {
            memset(q_struct, 0, 7 * sizeof(float));
        } else {
            float ir = 1.0f / (mx2 - mn2);
            float norm_sq = 0.0f;
            for (int j = 0; j < 7; j++) {
                q_struct[j] = (sv[j] - mn2) * ir;
                norm_sq += q_struct[j] * q_struct[j];
            }
            q_inv_struct_norm = 1.0f / sqrtf(norm_sq);
        }
    }

    /* Semantic scoring (accumulator via inverted index) */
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
            const unsigned short * restrict tfs = pl->tfs;
            int cnt = pl->count;
            for (int p = 0; p < cnt; p++)
                sem_acc[sids[p]] += qv * (float)tfs[p];
        }
        for (int i = 0; i < sentence_count; i++)
            sem_acc[i] *= sentences[i].inv_norm;
    }

    /* ---- Scoring + heap with lazy structural cosine ---- */
    double alpha_d = alpha, oma_d = 1.0 - alpha;
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    int q_struct_zero = (q_inv_struct_norm == 0.0f);

    for (int i = 0; i < sentence_count; i++) {
        double sem_score = (double)sem_acc[i];

        if (heap_size >= K) {
            double max_possible = alpha_d * sem_score + oma_d * 1.0;
            if (max_possible < heap[0].score) continue;
            if (max_possible == heap[0].score && i >= heap[0].index) continue;
        }

        double s_struct = 0.0;
        if (!q_struct_zero && sentences[i].inv_struct_norm != 0.0f) {
            const float *sv = sentences[i].struct_vec;
            float dot = 0.0f;
            for (int j = 0; j < 7; j++)
                dot += q_struct[j] * sv[j];
            s_struct = (double)(dot * q_inv_struct_norm * sentences[i].inv_struct_norm);
        }

        double score = alpha_d * sem_score + oma_d * s_struct;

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
