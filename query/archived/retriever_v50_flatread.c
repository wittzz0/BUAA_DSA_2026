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
 * retriever_v50_flatread.c - Flat buffer + read() IO (combines v48+v49)
 * Phase 1: Tokenize all sentences, store raw word indices in flat buffer
 *          (NO sorting, NO posting list construction)
 * Phase 2: After query is known, scan flat buffer for query-relevant words
 *          only, accumulate TF and compute semantic scores directly.
 * Saves: insertion sort per sentence, posting list alloc for non-query words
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
static char *arena_base;
static char *arena_ptr;
static void arena_init(void) {
    arena_base = (char *)mmap(NULL, ARENA_SIZE, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    arena_ptr = arena_base;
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

/* ---- Flat buffer for per-sentence word indices ---- */
/* offsets[si] = start index into flat_words for sentence si */
/* offsets[sentence_count] = total count */
static int *flat_words;       /* flat buffer of all word indices */
static int *sent_offsets;     /* sent_offsets[si] .. sent_offsets[si+1] */
static int flat_total = 0;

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

    /* read() document into arena (avoids mmap page-table overhead) */
    int fd = open("document.txt", O_RDONLY);
    if (fd < 0) _exit(1);
    struct stat st;
    fstat(fd, &st);
    long fsize = st.st_size;
    if (fsize == 0) _exit(0);
    posix_fadvise(fd, 0, fsize, POSIX_FADV_SEQUENTIAL);
    char *doc = (char *)arena_alloc(fsize + 1);
    {
        long total = 0;
        while (total < fsize) {
            long n = read(fd, doc + total, fsize - total);
            if (n <= 0) break;
            total += n;
        }
        fsize = total;
    }
    close(fd);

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
    sentences = (Sentence *)arena_alloc(MAX_SENTENCES * sizeof(Sentence));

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

    /* ---- Phase 1: Tokenize all sentences, store raw word indices in flat buffer ---- */
    /* Estimate flat buffer size: roughly fsize/5 words max */
    int flat_cap = (int)(fsize / 3) + 1024;
    flat_words = (int *)arena_alloc((size_t)flat_cap * sizeof(int));
    sent_offsets = (int *)arena_alloc((MAX_SENTENCES + 1) * sizeof(int));

    /* Per-sentence norm^2 accumulator - we need to compute inv_norm later */
    /* Since we're not sorting, we can't easily compute norm during tokenization. */
    /* We'll store word counts per sentence and recompute norm in phase 2 using */
    /* a temporary per-word-in-sentence TF counter. */
    /* Actually, for inv_norm we need sum of tf^2 for ALL words in the sentence, */
    /* not just query words. So we need to compute it during phase 1. */
    /* Approach: use a small hash/counter per sentence to compute norm_sq. */
    /* OR: we can compute norm_sq by scanning the flat buffer after sorting. */
    /* Better: track norm_sq incrementally using a temporary array indexed by word_id. */

    /* We'll use a "last_seen" trick: for each word, track when we last saw it and */
    /* accumulate tf. At sentence boundaries, finalize. */
    /* This is complex. Simpler: just compute norm_sq per sentence using a local counter. */

    /* Actually the simplest approach that avoids sorting:
     * During tokenization, for each word occurrence, just append to flat buffer.
     * To compute inv_norm (which needs sum of tf^2), we use a temporary hash map
     * per sentence. But that's expensive.
     *
     * Better approach: use a global array of size dict_size indexed by word_id,
     * storing the "current sentence" tf. Reset lazily.
     *
     * Actually, let's use a different strategy:
     * - Store words in flat buffer (unsorted)
     * - After all sentences processed, for each sentence scan its words,
     *   use a small local sort or counting to get tf^2 sum.
     *
     * But this reintroduces sorting cost...
     *
     * BEST APPROACH: Use a global tf_counter array (size = max dict_size).
     * For each sentence, increment tf_counter[word_id] for each word.
     * At end of sentence, compute norm_sq from the touched entries, then reset them.
     * This is O(words_in_sentence) per sentence with no sorting needed.
     */

    /* We'll allocate a large tf_counter after dict processing. But we don't know
     * dict_size yet. So we'll allocate a large buffer up front. */
    int *tf_counter = (int *)mmap(NULL, HASH_SIZE * sizeof(int),
                                  PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    /* touched list for resetting tf_counter */
    int *touched = (int *)arena_alloc(4096 * sizeof(int));
    int touched_cap = 4096;

    char lbuf[256];

    for (int si = 0; si < sentence_count; si++) {
        const char * restrict text = doc + sent_start[si];
        const int len = sent_len_a[si];

        sent_offsets[si] = flat_total;

        /* Merged pass: tokenize words AND count structural chars */
        int word_count = 0;
        int touched_count = 0;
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

            /* Append to flat buffer */
            if (__builtin_expect(flat_total >= flat_cap, 0)) {
                int nc = flat_cap * 2;
                int *nf = (int *)arena_alloc((size_t)nc * sizeof(int));
                memcpy(nf, flat_words, (size_t)flat_total * sizeof(int));
                flat_words = nf;
                flat_cap = nc;
            }
            flat_words[flat_total++] = didx;

            /* Track tf for norm computation */
            if (tf_counter[didx] == 0) {
                if (__builtin_expect(touched_count >= touched_cap, 0)) {
                    int nc = touched_cap * 2;
                    int *nt = (int *)arena_alloc(nc * sizeof(int));
                    memcpy(nt, touched, touched_count * sizeof(int));
                    touched = nt;
                    touched_cap = nc;
                }
                touched[touched_count++] = didx;
            }
            tf_counter[didx]++;
        }

        /* Compute inv_norm from tf_counter */
        if (touched_count == 0) {
            sentences[si].inv_norm = 0.0f;
        } else {
            float nsq = 0.0f;
            for (int t = 0; t < touched_count; t++) {
                int wid = touched[t];
                int tf = tf_counter[wid];
                nsq += (float)(tf * tf);
                tf_counter[wid] = 0; /* reset for next sentence */
            }
            sentences[si].inv_norm = 1.0f / sqrtf(nsq);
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
    }
    sent_offsets[sentence_count] = flat_total;

    /* ---- Process query ---- */
    int q_word_count = 0, q_idx_count = 0;
    double q_twlen = 0, q_twlen_sq = 0, q_tvr = 0;
    int q_tmp_cap = 256;
    int *q_tmp_idx = (int *)arena_alloc(q_tmp_cap * sizeof(int));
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
                if (q_idx_count >= q_tmp_cap) {
                    int nc = q_tmp_cap * 2;
                    int *nt = (int *)arena_alloc(nc * sizeof(int));
                    memcpy(nt, q_tmp_idx, q_idx_count * sizeof(int));
                    q_tmp_idx = nt; q_tmp_cap = nc;
                }
                q_tmp_idx[q_idx_count++] = didx;
            }
        }
    }

    /* Query normalized TF vector */
    int *q_indices = NULL;
    float *q_values = NULL;
    int q_nnz = 0;
    if (q_idx_count > 0) {
        /* Sort query word indices */
        for (int a = 1; a < q_idx_count; a++) {
            int key = q_tmp_idx[a]; int b = a-1;
            while (b >= 0 && q_tmp_idx[b] > key) { q_tmp_idx[b+1]=q_tmp_idx[b]; b--; }
            q_tmp_idx[b+1] = key;
        }
        int nnz = 1;
        for (int a = 1; a < q_idx_count; a++)
            if (q_tmp_idx[a] != q_tmp_idx[a-1]) nnz++;
        q_indices = (int *)arena_alloc(nnz * sizeof(int));
        q_values = (float *)arena_alloc(nnz * sizeof(float));
        float nsq = 0.0f;
        int k = 0, a = 0;
        while (a < q_idx_count) {
            int cur = q_tmp_idx[a], tf = 0;
            while (a < q_idx_count && q_tmp_idx[a] == cur) { tf++; a++; }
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

    /* ---- Phase 2: Compute semantic scores using flat buffer ---- */
    /* For each query word, scan flat buffer per sentence to count tf */
    /* Use a bitmap/set to quickly check if a word is a query word */

    if (K > sentence_count) K = sentence_count;
    if (K <= 0) _exit(0);

    float *sem_acc = (float *)arena_alloc(sentence_count * sizeof(float));
    memset(sem_acc, 0, sentence_count * sizeof(float));

    if (q_nnz > 0) {
        /* Build a lookup: for each query word index, store its normalized query tf value */
        /* Use the tf_counter array (already zeroed) as a "is query word" flag + value store */
        /* We need float values, so use a separate float array indexed by word_id */
        float *q_word_val = (float *)arena_alloc((size_t)dict_size * sizeof(float));
        memset(q_word_val, 0, (size_t)dict_size * sizeof(float));
        for (int qi = 0; qi < q_nnz; qi++) {
            q_word_val[q_indices[qi]] = q_values[qi];
        }

        /* For each sentence, scan its words in the flat buffer and accumulate semantic dot product */
        for (int si = 0; si < sentence_count; si++) {
            int start = sent_offsets[si];
            int end = sent_offsets[si + 1];
            if (start == end) continue;

            float dot = 0.0f;
            /* We need tf of each query word in this sentence.
             * Use tf_counter (already zeroed) as scratch. */
            int local_touched_count = 0;

            for (int p = start; p < end; p++) {
                int wid = flat_words[p];
                if (q_word_val[wid] != 0.0f) {
                    if (tf_counter[wid] == 0) {
                        touched[local_touched_count++] = wid;
                    }
                    tf_counter[wid]++;
                }
            }

            /* Compute dot product from touched query words */
            for (int t = 0; t < local_touched_count; t++) {
                int wid = touched[t];
                dot += q_word_val[wid] * (float)tf_counter[wid];
                tf_counter[wid] = 0; /* reset */
            }

            sem_acc[si] = dot * sentences[si].inv_norm;
        }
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

        /* Compute structural cosine only when needed */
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
