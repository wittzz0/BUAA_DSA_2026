#pragma GCC optimize("O3,unroll-loops,no-stack-protector")

#define _GNU_SOURCE
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>

/* ============================================================
 * retriever_v16_cache.c - Cache-optimized retriever
 * Focus: L1/L2 cache efficiency through smaller data structures,
 * sequential access patterns, and lazy computation.
 * ============================================================ */

/* Smaller dict hash table: 32768 entries * 20 bytes = 640KB
 * Still larger than L2 but much better than 2.5MB original.
 * With typical ~15k unique words, load factor ~0.46 = few probes */
#define HASH_SIZE       32768u
#define HASH_MASK       32767u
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

/* ---- Dictionary (compact, fits better in cache) ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    int index;
    int len;
} DictEntry;

static DictEntry dict_table[HASH_SIZE];  /* Stack-allocated, ~640KB */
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

/* ---- Sentence data: SEPARATED for cache efficiency ----
 * Instead of one large Sentence struct (72+ bytes), we use
 * separate arrays (Structure-of-Arrays). This way the scoring
 * loop only touches the arrays it needs. */

/* Per-sentence data stored in separate cache-friendly arrays */
static const char **sent_orig;       /* original text pointer */
static int *sent_orig_len;           /* original length */
static float *sent_inv_norm;         /* 1/||semantic_vec|| */
/* Structural vectors stored as float[7] instead of double[7] to halve memory */
static float *sent_struct_flat;      /* sentence_count * 7 floats, packed contiguously */

static int sentence_count = 0;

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
    inv_init(8192);

    /* Allocate SoA arrays */
    sent_orig = (const char **)arena_alloc(MAX_SENTENCES * sizeof(const char *));
    sent_orig_len = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));
    sent_inv_norm = (float *)arena_alloc(MAX_SENTENCES * sizeof(float));
    sent_struct_flat = (float *)arena_alloc(MAX_SENTENCES * 7 * sizeof(float));

    /* ---- Split sentences (fast single scan) ---- */
    int *sent_start = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));
    int *sent_len_a = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));
    {
        int start = 0;
        for (int i = 0; i < (int)fsize; i++) {
            if (char_flags[(unsigned char)doc[i]] & CF_SENT_END) {
                sent_start[sentence_count] = start;
                sent_len_a[sentence_count] = i - start + 1;
                sent_orig[sentence_count] = doc + start;
                sent_orig_len[sentence_count] = i - start + 1;
                sentence_count++;
                start = i + 1;
            }
        }
        if (start < (int)fsize) {
            sent_start[sentence_count] = start;
            sent_len_a[sentence_count] = (int)fsize - start;
            sent_orig[sentence_count] = doc + start;
            sent_orig_len[sentence_count] = (int)fsize - start;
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

        /* Structural vector - compute and store as float in flat array */
        float *sv_out = &sent_struct_flat[si * 7];
        if (word_count == 0) {
            memset(sv_out, 0, 7 * sizeof(float));
        } else {
            double avg = total_wlen / word_count;
            double sv[7];
            sv[0] = avg;
            sv[1] = total_wlen_sq / word_count - avg * avg;
            sv[2] = (double)word_count;
            sv[3] = total_vowel_ratio / word_count;
            sv[4] = s_eff > 0 ? (double)s_punct / s_eff : 0.0;
            sv[5] = s_eff > 0 ? (double)s_upper / s_eff : 0.0;
            sv[6] = s_eff > 0 ? (double)s_digit / s_eff : 0.0;
            double mn = sv[0], mx = sv[0];
            for (int j = 1; j < 7; j++) {
                if (sv[j] < mn) mn = sv[j];
                if (sv[j] > mx) mx = sv[j];
            }
            if (mx == mn) {
                memset(sv_out, 0, 7 * sizeof(float));
            } else {
                double ir = 1.0 / (mx - mn);
                for (int j = 0; j < 7; j++)
                    sv_out[j] = (float)((sv[j] - mn) * ir);
            }
        }

        /* Inverted index */
        if (idx_count == 0) {
            sent_inv_norm[si] = 0.0f;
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
            sent_inv_norm[si] = 1.0f / sqrtf(nsq);
        }
    }

    inv_ensure(dict_size);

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

    /* Query structural vector as float */
    float q_struct[7];
    float q_sn = 0.0f;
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
            memset(q_struct, 0, 7 * sizeof(float));
        } else {
            double ir = 1.0 / (mx - mn);
            for (int j = 0; j < 7; j++)
                q_struct[j] = (float)((sv[j] - mn) * ir);
        }
        /* Compute query structural norm */
        float sn2 = 0.0f;
        for (int j = 0; j < 7; j++) sn2 += q_struct[j] * q_struct[j];
        q_sn = sqrtf(sn2);
    }

    /* ---- Scoring ---- */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) _exit(0);

    float *sem_acc = (float *)arena_alloc(sentence_count * sizeof(float));
    memset(sem_acc, 0, sentence_count * sizeof(float));

    /* Semantic scoring via inverted index scatter */
    if (q_nnz > 0) {
        for (int qi = 0; qi < q_nnz; qi++) {
            int widx = q_indices[qi];
            float qv = q_values[qi];
            if (widx >= inv_cap) continue;
            const PostingList *pl = &inv_index[widx];
            const int * restrict sids = pl->sent_ids;
            const unsigned short * restrict tfs = pl->tfs;
            int cnt = pl->count;
            /* Posting lists are already in sent_id order (added sequentially).
             * This means sem_acc[] accesses are roughly sequential → prefetcher-friendly */
            for (int p = 0; p < cnt; p++)
                sem_acc[sids[p]] += qv * (float)tfs[p];
        }
        /* Multiply by inv_norm - sequential sweep */
        for (int i = 0; i < sentence_count; i++)
            sem_acc[i] *= sent_inv_norm[i];
    }

    /* Combined scoring + heap with LAZY structural computation.
     * Key insight: Many sentences have sem_acc = 0.0 (they share no words with query).
     * For those, we still need structural score. But for heap pruning, we can check
     * if the maximum possible score (alpha*sem + (1-alpha)*1.0) can beat the heap min.
     * If not, skip structural computation entirely. */
    double alpha_d = alpha, oma_d = 1.0 - alpha;
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    /* Precompute structural scores in a cache-friendly sequential scan.
     * sent_struct_flat is packed float[7] per sentence = 28 bytes/sentence.
     * This is much more cache-friendly than 72-byte Sentence structs. */
    float *struct_scores = (float *)arena_alloc(sentence_count * sizeof(float));
    if (q_sn == 0.0f) {
        memset(struct_scores, 0, sentence_count * sizeof(float));
    } else {
        float inv_qsn = 1.0f / q_sn;
        for (int i = 0; i < sentence_count; i++) {
            const float *sv = &sent_struct_flat[i * 7];
            float dot = 0.0f, nb = 0.0f;
            /* Unrolled 7-element dot products */
            dot = q_struct[0]*sv[0] + q_struct[1]*sv[1] + q_struct[2]*sv[2] +
                  q_struct[3]*sv[3] + q_struct[4]*sv[4] + q_struct[5]*sv[5] +
                  q_struct[6]*sv[6];
            nb  = sv[0]*sv[0] + sv[1]*sv[1] + sv[2]*sv[2] +
                  sv[3]*sv[3] + sv[4]*sv[4] + sv[5]*sv[5] + sv[6]*sv[6];
            if (nb == 0.0f)
                struct_scores[i] = 0.0f;
            else
                struct_scores[i] = dot * inv_qsn / sqrtf(nb);
        }
    }

    /* Final scoring loop - all data accessed sequentially */
    for (int i = 0; i < sentence_count; i++) {
        double score = alpha_d * (double)sem_acc[i] + oma_d * (double)struct_scores[i];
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
        const char *s = sent_orig[idx];
        int slen = sent_orig_len[idx];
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
