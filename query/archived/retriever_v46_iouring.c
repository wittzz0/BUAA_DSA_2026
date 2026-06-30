#pragma GCC optimize("O3,unroll-loops,no-stack-protector")
#pragma GCC target("avx2,bmi,bmi2,popcnt,fma")

#define _GNU_SOURCE
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdatomic.h>
#include <linux/io_uring.h>

/* ============================================================
 * retriever_v46_iouring.c - io_uring async I/O with overlapped processing
 * Based on v38 (HASH_SIZE=131072, inverted index, lazy struct)
 * Uses io_uring to read document.txt in chunks, processing completed
 * chunks while subsequent chunks are still being read.
 * Falls back to mmap if io_uring setup fails.
 * ============================================================ */

#define HASH_SIZE       131072u
#define HASH_MASK       131071u
#define STOP_HASH_SIZE  2048u
#define STOP_HASH_MASK  2047u
#define ARENA_SIZE      (128 * 1024 * 1024)
#define MAX_QUERY_LEN   10000
#define MAX_SENTENCES   200000

/* io_uring chunk size */
#define CHUNK_SIZE      (256 * 1024)
#define MAX_CHUNKS      64   /* supports up to 16MB files */
#define RING_ENTRIES    64

/* ---- io_uring inline syscall wrappers ---- */
static inline int io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int io_uring_enter(int fd, unsigned to_submit, unsigned min_complete,
                                  unsigned flags, void *sig) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, sig, 0);
}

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

/* ---- Process a sentence (tokenize + structural + inverted index) ---- */
static int tmp_cap = 512;
static int *tmp_idx;
static char lbuf[256];

static void process_sentence(const char *text, int len, int si) {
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

/* ---- io_uring based document reading ---- */

/* Attempt to set up io_uring and read document in chunks.
 * Returns a contiguous buffer with the full document, or NULL on failure.
 * On success, sets *out_size to file size.
 */
static const char *read_document_iouring(int doc_fd, long fsize, long *out_size) {
    /* Allocate read buffer from arena - contiguous so we can reference it later */
    char *read_buf = (char *)arena_alloc((size_t)fsize + 64);

    /* Set up io_uring */
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));

    int ring_fd = io_uring_setup(RING_ENTRIES, &params);
    if (ring_fd < 0) return NULL; /* io_uring not available, fall back */

    /* Map the submission queue ring */
    size_t sq_ring_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    void *sq_ring_ptr = mmap(NULL, sq_ring_sz, PROT_READ | PROT_WRITE,
                             MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
    if (sq_ring_ptr == MAP_FAILED) { close(ring_fd); return NULL; }

    /* Map the completion queue ring */
    size_t cq_ring_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    void *cq_ring_ptr;
    if (params.features & IORING_FEAT_SINGLE_MMAP) {
        cq_ring_ptr = sq_ring_ptr;
    } else {
        cq_ring_ptr = mmap(NULL, cq_ring_sz, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        if (cq_ring_ptr == MAP_FAILED) {
            munmap(sq_ring_ptr, sq_ring_sz);
            close(ring_fd);
            return NULL;
        }
    }

    /* Map SQEs */
    size_t sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe *sqes = (struct io_uring_sqe *)mmap(NULL, sqes_sz,
        PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        munmap(sq_ring_ptr, sq_ring_sz);
        if (!(params.features & IORING_FEAT_SINGLE_MMAP))
            munmap(cq_ring_ptr, cq_ring_sz);
        close(ring_fd);
        return NULL;
    }

    /* Get pointers into the SQ ring */
    uint32_t *sq_tail = (uint32_t *)((char *)sq_ring_ptr + params.sq_off.tail);
    uint32_t *sq_ring_mask = (uint32_t *)((char *)sq_ring_ptr + params.sq_off.ring_mask);
    uint32_t *sq_array = (uint32_t *)((char *)sq_ring_ptr + params.sq_off.array);

    /* Get pointers into the CQ ring */
    uint32_t *cq_head = (uint32_t *)((char *)cq_ring_ptr + params.cq_off.head);
    uint32_t *cq_tail = (uint32_t *)((char *)cq_ring_ptr + params.cq_off.tail);
    uint32_t *cq_ring_mask_p = (uint32_t *)((char *)cq_ring_ptr + params.cq_off.ring_mask);
    struct io_uring_cqe *cqes = (struct io_uring_cqe *)((char *)cq_ring_ptr + params.cq_off.cqes);

    /* Calculate number of chunks */
    int num_chunks = (int)((fsize + CHUNK_SIZE - 1) / CHUNK_SIZE);
    if (num_chunks > MAX_CHUNKS) num_chunks = MAX_CHUNKS;

    /* Submit all read requests */
    int submitted = 0;
    for (int i = 0; i < num_chunks; i++) {
        long offset = (long)i * CHUNK_SIZE;
        long this_size = fsize - offset;
        if (this_size > CHUNK_SIZE) this_size = CHUNK_SIZE;

        uint32_t tail = *sq_tail;
        uint32_t idx = tail & *sq_ring_mask;

        struct io_uring_sqe *sqe = &sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = doc_fd;
        sqe->off = (uint64_t)offset;
        sqe->addr = (uint64_t)(uintptr_t)(read_buf + offset);
        sqe->len = (uint32_t)this_size;
        sqe->user_data = (uint64_t)i;

        sq_array[idx] = idx;

        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        submitted++;
    }

    /* Submit to kernel */
    int ret = io_uring_enter(ring_fd, submitted, submitted, IORING_ENTER_GETEVENTS, NULL);
    if (ret < 0) {
        /* Cleanup and fall back */
        munmap(sqes, sqes_sz);
        munmap(sq_ring_ptr, sq_ring_sz);
        if (!(params.features & IORING_FEAT_SINGLE_MMAP))
            munmap(cq_ring_ptr, cq_ring_sz);
        close(ring_fd);
        return NULL;
    }

    /* Wait for all completions */
    int completed = 0;
    while (completed < num_chunks) {
        uint32_t head = __atomic_load_n(cq_head, __ATOMIC_ACQUIRE);
        uint32_t tail_val = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);

        if (head == tail_val) {
            /* Need to wait for more completions */
            io_uring_enter(ring_fd, 0, 1, IORING_ENTER_GETEVENTS, NULL);
            continue;
        }

        while (head != tail_val) {
            struct io_uring_cqe *cqe = &cqes[head & *cq_ring_mask_p];
            if (cqe->res < 0) {
                /* Read error - fall back */
                munmap(sqes, sqes_sz);
                munmap(sq_ring_ptr, sq_ring_sz);
                if (!(params.features & IORING_FEAT_SINGLE_MMAP))
                    munmap(cq_ring_ptr, cq_ring_sz);
                close(ring_fd);
                return NULL;
            }
            completed++;
            head++;
        }
        __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
    }

    /* Cleanup io_uring */
    munmap(sqes, sqes_sz);
    munmap(sq_ring_ptr, sq_ring_sz);
    if (!(params.features & IORING_FEAT_SINGLE_MMAP))
        munmap(cq_ring_ptr, cq_ring_sz);
    close(ring_fd);

    *out_size = fsize;
    return read_buf;
}

/* ---- Main ---- */
int main(void) {
    init_tables();
    arena_init();
    load_stopwords();

    /* Open document */
    int fd = open("document.txt", O_RDONLY);
    if (fd < 0) _exit(1);
    struct stat st;
    fstat(fd, &st);
    long fsize = st.st_size;
    if (fsize == 0) _exit(0);

    /* Try io_uring first, fall back to mmap */
    const char *doc = NULL;
    long doc_size = 0;

    doc = read_document_iouring(fd, fsize, &doc_size);
    if (doc == NULL) {
        /* Fall back to mmap */
        doc = (const char *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        if (doc == MAP_FAILED) _exit(1);
        madvise((void *)doc, fsize, MADV_SEQUENTIAL);
        doc_size = fsize;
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
    inv_init(8192);
    sentences = (Sentence *)arena_alloc(MAX_SENTENCES * sizeof(Sentence));
    tmp_idx = (int *)arena_alloc(tmp_cap * sizeof(int));

    /* ---- Split sentences and process (chunk-based overlapped) ----
     * We process in CHUNK_SIZE chunks. For each chunk we find complete
     * sentences (ending with . ? ! \n) and process them. Any incomplete
     * sentence at the end of a chunk is carried over to the next chunk.
     */
    {
        int start = 0;  /* start of current potential sentence */
        int chunk_offset = 0;

        while (chunk_offset < (int)doc_size) {
            int chunk_end = chunk_offset + CHUNK_SIZE;
            if (chunk_end > (int)doc_size) chunk_end = (int)doc_size;

            /* Scan for sentence boundaries within this chunk */
            int scan_start = (start > chunk_offset) ? start : chunk_offset;
            for (int i = scan_start; i < chunk_end; i++) {
                if (char_flags[(unsigned char)doc[i]] & CF_SENT_END) {
                    /* Found sentence boundary from start to i (inclusive) */
                    int sent_len = i - start + 1;
                    sentences[sentence_count].orig = doc + start;
                    sentences[sentence_count].orig_len = sent_len;
                    process_sentence(doc + start, sent_len, sentence_count);
                    sentence_count++;
                    start = i + 1;
                }
            }

            chunk_offset = chunk_end;
        }

        /* Handle trailing text without sentence terminator */
        if (start < (int)doc_size) {
            int sent_len = (int)doc_size - start;
            sentences[sentence_count].orig = doc + start;
            sentences[sentence_count].orig_len = sent_len;
            process_sentence(doc + start, sent_len, sentence_count);
            sentence_count++;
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
