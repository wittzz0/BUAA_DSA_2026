# Retriever.c Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rewrite retriever.c to use dynamic memory allocation, hash-based dictionary lookup, and qsort — eliminating 400MB+ of static arrays and reducing time complexity — while preserving identical algorithmic output.

**Architecture:** Single-file C99 rewrite. Hash table (djb2 + chaining) for dictionary, heap-allocated dense vectors sized to actual dict_size, qsort for ranking. All other logic (sentence splitting, tokenization, vectorization math, normalization, cosine similarity) preserved exactly.

**Tech Stack:** C99, standard library only (stdio, stdlib, string, ctype, math)

---

## File Structure

- Modify: `retriever.c` (complete rewrite, single file)

---

### Task 1: Scaffold — Includes, Constants, and Data Structures

**Files:**
- Modify: `retriever.c` (replace entire file)

- [ ] **Step 1: Write the new file header with all data structures**

Replace the entire `retriever.c` with:

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#define HASH_SIZE 100003

typedef struct HashEntry {
    char *word;
    int index;
    struct HashEntry *next;
} HashEntry;

typedef struct {
    char *original;
    char **words;
    int word_count;
} Sentence;

// Global state
static HashEntry *hash_table[HASH_SIZE];
static char **dict_words = NULL;
static int dict_size = 0;
static int dict_cap = 0;

static char **stopwords = NULL;
static int stopword_count = 0;

static Sentence *sentences = NULL;
static int sentence_count = 0;
static int sentence_cap = 0;
```

- [ ] **Step 2: Verify it compiles (empty main)**

Append a minimal main:

```c
int main(void) { return 0; }
```

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: compiles with no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "refactor: scaffold optimized retriever with dynamic data structures"
```

---

### Task 2: Hash Table Dictionary

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement djb2 hash and dictionary functions**

Add after the global declarations, before `main`:

```c
static unsigned int djb2_hash(const char *str) {
    unsigned int hash = 5381;
    int c;
    while ((c = (unsigned char)*str++))
        hash = ((hash << 5) + hash) + c;
    return hash % HASH_SIZE;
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

static int dict_insert(const char *word) {
    int idx = dict_lookup(word);
    if (idx >= 0) return idx;
    // Add to dict_words array
    if (dict_size >= dict_cap) {
        dict_cap = dict_cap == 0 ? 256 : dict_cap * 2;
        dict_words = realloc(dict_words, dict_cap * sizeof(char *));
    }
    dict_words[dict_size] = strdup(word);
    // Add to hash table
    unsigned int h = djb2_hash(word);
    HashEntry *e = malloc(sizeof(HashEntry));
    e->word = dict_words[dict_size];
    e->index = dict_size;
    e->next = hash_table[h];
    hash_table[h] = e;
    return dict_size++;
}
```

- [ ] **Step 2: Compile and verify**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "feat: add hash table dictionary with djb2 hashing"
```

---

### Task 3: Stopword Loading with Binary Search

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement stopword loading and lookup**

Add after the dictionary functions:

```c
static void load_stopwords(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) return;
    int cap = 256;
    stopwords = malloc(cap * sizeof(char *));
    char buf[256];
    while (fscanf(f, "%255s", buf) == 1) {
        if (stopword_count >= cap) {
            cap *= 2;
            stopwords = realloc(stopwords, cap * sizeof(char *));
        }
        stopwords[stopword_count++] = strdup(buf);
    }
    fclose(f);
}

static int is_stopword(const char *word) {
    int lo = 0, hi = stopword_count - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        int cmp = strcmp(word, stopwords[mid]);
        if (cmp == 0) return 1;
        if (cmp < 0) hi = mid - 1;
        else lo = mid + 1;
    }
    return 0;
}
```

- [ ] **Step 2: Compile and verify**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "feat: add dynamic stopword loading with binary search"
```

---

### Task 4: Sentence Splitting

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement sentence splitting with dynamic array**

Add after stopword functions:

```c
static void add_sentence(const char *text, int len) {
    if (len <= 0) return;
    if (sentence_count >= sentence_cap) {
        sentence_cap = sentence_cap == 0 ? 64 : sentence_cap * 2;
        sentences = realloc(sentences, sentence_cap * sizeof(Sentence));
    }
    Sentence *s = &sentences[sentence_count];
    s->original = malloc(len + 1);
    memcpy(s->original, text, len);
    s->original[len] = '\0';
    s->words = NULL;
    s->word_count = 0;
    sentence_count++;
}

static void split_sentences(const char *doc, int doc_len) {
    int start = 0;
    for (int i = 0; i < doc_len; i++) {
        if (doc[i] == '.' || doc[i] == '?' || doc[i] == '!' || doc[i] == '\n') {
            add_sentence(doc + start, i - start + 1);
            start = i + 1;
        }
    }
    if (start < doc_len) {
        add_sentence(doc + start, doc_len - start);
    }
}
```

- [ ] **Step 2: Compile and verify**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "feat: add dynamic sentence splitting"
```

---

### Task 5: Tokenization

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement tokenizer with dynamic word storage**

Add after sentence splitting:

```c
static int is_separator(char c) {
    if (c == '\'') return 0;
    if (isspace((unsigned char)c)) return 1;
    if (ispunct((unsigned char)c)) return 1;
    return 0;
}

static void tokenize_sentence(Sentence *s) {
    const char *text = s->original;
    int len = strlen(text);
    int cap = 32;
    s->words = malloc(cap * sizeof(char *));
    s->word_count = 0;
    int i = 0;
    while (i < len) {
        while (i < len && is_separator(text[i])) i++;
        if (i >= len) break;
        int start = i;
        while (i < len && !is_separator(text[i])) i++;
        int wlen = i - start;
        if (wlen > 0) {
            char *word = malloc(wlen + 1);
            for (int j = 0; j < wlen; j++)
                word[j] = tolower((unsigned char)text[start + j]);
            word[wlen] = '\0';
            if (!is_stopword(word)) {
                if (s->word_count >= cap) {
                    cap *= 2;
                    s->words = realloc(s->words, cap * sizeof(char *));
                }
                s->words[s->word_count++] = word;
            } else {
                free(word);
            }
        }
    }
}
```

- [ ] **Step 2: Compile and verify**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "feat: add tokenizer with dynamic word allocation"
```

---

### Task 6: Dictionary Building and Semantic Vectors

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement dictionary building and TF vector computation**

Add after tokenization:

```c
static void build_dictionary(void) {
    for (int i = 0; i < sentence_count; i++) {
        for (int j = 0; j < sentences[i].word_count; j++) {
            dict_insert(sentences[i].words[j]);
        }
    }
}

static void compute_semantic_vector(Sentence *s, double *vec) {
    memset(vec, 0, dict_size * sizeof(double));
    for (int j = 0; j < s->word_count; j++) {
        int idx = dict_lookup(s->words[j]);
        if (idx >= 0) vec[idx] += 1.0;
    }
}
```

- [ ] **Step 2: Compile and verify**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "feat: add dictionary building and semantic vector computation"
```

---

### Task 7: Structural Vector Computation

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement structural feature vector (7 dimensions)**

Add after semantic vector functions:

```c
static int is_vowel(char c) {
    c = tolower((unsigned char)c);
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
}

static void compute_structural_vector(Sentence *s, double *vec) {
    int n = s->word_count;
    if (n == 0) {
        memset(vec, 0, 7 * sizeof(double));
        return;
    }
    double total_len = 0, total_len_sq = 0, total_vowel_ratio = 0;
    for (int i = 0; i < n; i++) {
        int wlen = strlen(s->words[i]);
        total_len += wlen;
        total_len_sq += (double)wlen * wlen;
        int vowels = 0;
        for (int j = 0; j < wlen; j++) {
            if (is_vowel(s->words[i][j])) vowels++;
        }
        total_vowel_ratio += (double)vowels / wlen;
    }
    double avg_len = total_len / n;
    double variance = total_len_sq / n - avg_len * avg_len;
    double avg_vowel = total_vowel_ratio / n;

    const char *orig = s->original;
    int slen = strlen(orig);
    int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
    for (int i = 0; i < slen; i++) {
        unsigned char c = orig[i];
        if (!isspace(c)) {
            effective_chars++;
            if (ispunct(c)) punct_count++;
            if (isupper(c)) upper_count++;
            if (isdigit(c)) digit_count++;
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
```

- [ ] **Step 2: Compile and verify**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "feat: add structural vector computation"
```

---

### Task 8: Normalization and Cosine Similarity

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement L2 normalization, Min-Max normalization, and cosine similarity**

Add after structural vector:

```c
static void l2_normalize(const double *vec, double *out, int dim) {
    double norm = 0;
    for (int i = 0; i < dim; i++) norm += vec[i] * vec[i];
    norm = sqrt(norm);
    if (norm == 0) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    for (int i = 0; i < dim; i++) out[i] = vec[i] / norm;
}

static void minmax_normalize(const double *vec, double *out, int dim) {
    double mn = vec[0], mx = vec[0];
    for (int i = 1; i < dim; i++) {
        if (vec[i] < mn) mn = vec[i];
        if (vec[i] > mx) mx = vec[i];
    }
    double range = mx - mn;
    if (range == 0) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    for (int i = 0; i < dim; i++) out[i] = (vec[i] - mn) / range;
}

static double cosine_similarity(const double *a, const double *b, int dim) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < dim; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0 || nb == 0) return 0;
    return dot / (sqrt(na) * sqrt(nb));
}
```

- [ ] **Step 2: Compile and verify**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors

- [ ] **Step 3: Commit**

```bash
git add retriever.c
git commit -m "feat: add normalization and cosine similarity"
```

---

### Task 9: Main Function — Complete Pipeline

**Files:**
- Modify: `retriever.c`

- [ ] **Step 1: Implement the full main function with qsort**

Replace the placeholder `main` with:

```c
typedef struct {
    int index;
    double score;
} ScoreEntry;

static int score_compare(const void *a, const void *b) {
    const ScoreEntry *sa = (const ScoreEntry *)a;
    const ScoreEntry *sb = (const ScoreEntry *)b;
    if (sb->score > sa->score) return 1;
    if (sb->score < sa->score) return -1;
    return sa->index - sb->index;
}

int main(void) {
    load_stopwords("stopList.txt");

    // Read document
    FILE *f = fopen("document.txt", "r");
    if (!f) { fprintf(stderr, "Cannot open document.txt\n"); return 1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *doc = malloc(fsize + 1);
    fsize = fread(doc, 1, fsize, f);
    doc[fsize] = '\0';
    fclose(f);

    // Read query, alpha, K
    char query[10000];
    double alpha;
    int K;
    fgets(query, sizeof(query), stdin);
    int qlen = strlen(query);
    if (qlen > 0 && query[qlen - 1] == '\n') query[qlen - 1] = '\0';
    scanf("%lf", &alpha);
    scanf("%d", &K);

    // Split and tokenize document
    split_sentences(doc, (int)fsize);
    for (int i = 0; i < sentence_count; i++) {
        tokenize_sentence(&sentences[i]);
    }
    build_dictionary();

    // Allocate vectors for all sentences
    double **sem_vecs = malloc(sentence_count * sizeof(double *));
    double **sem_norms = malloc(sentence_count * sizeof(double *));
    double (*struct_vecs)[7] = malloc(sentence_count * sizeof(double[7]));
    double (*struct_norms)[7] = malloc(sentence_count * sizeof(double[7]));

    for (int i = 0; i < sentence_count; i++) {
        sem_vecs[i] = calloc(dict_size, sizeof(double));
        sem_norms[i] = malloc(dict_size * sizeof(double));
        compute_semantic_vector(&sentences[i], sem_vecs[i]);
        compute_structural_vector(&sentences[i], struct_vecs[i]);
    }

    // Process query
    Sentence query_sent;
    query_sent.original = query;
    query_sent.words = NULL;
    query_sent.word_count = 0;
    tokenize_sentence(&query_sent);

    double *query_sem = calloc(dict_size, sizeof(double));
    double *query_sem_norm = malloc(dict_size * sizeof(double));
    double query_struct[7], query_struct_norm[7];

    compute_semantic_vector(&query_sent, query_sem);
    compute_structural_vector(&query_sent, query_struct);

    // Normalize
    l2_normalize(query_sem, query_sem_norm, dict_size);
    minmax_normalize(query_struct, query_struct_norm, 7);

    for (int i = 0; i < sentence_count; i++) {
        l2_normalize(sem_vecs[i], sem_norms[i], dict_size);
        minmax_normalize(struct_vecs[i], struct_norms[i], 7);
    }

    // Compute scores and sort
    ScoreEntry *entries = malloc(sentence_count * sizeof(ScoreEntry));
    for (int i = 0; i < sentence_count; i++) {
        double s_sem = cosine_similarity(query_sem_norm, sem_norms[i], dict_size);
        double s_struct = cosine_similarity(query_struct_norm, struct_norms[i], 7);
        entries[i].index = i;
        entries[i].score = alpha * s_sem + (1.0 - alpha) * s_struct;
    }
    qsort(entries, sentence_count, sizeof(ScoreEntry), score_compare);

    // Output top-K
    for (int i = 0; i < K && i < sentence_count; i++) {
        const char *s = sentences[entries[i].index].original;
        while (*s && isspace((unsigned char)*s)) s++;
        printf("%s\n", s);
    }

    // Cleanup
    free(doc);
    free(query_sem);
    free(query_sem_norm);
    free(entries);
    for (int i = 0; i < sentence_count; i++) {
        free(sem_vecs[i]);
        free(sem_norms[i]);
        free(sentences[i].original);
        for (int j = 0; j < sentences[i].word_count; j++)
            free(sentences[i].words[j]);
        free(sentences[i].words);
    }
    free(sem_vecs);
    free(sem_norms);
    free(struct_vecs);
    free(struct_norms);
    free(sentences);
    for (int i = 0; i < dict_size; i++) free(dict_words[i]);
    free(dict_words);
    for (int i = 0; i < stopword_count; i++) free(stopwords[i]);
    free(stopwords);
    for (int i = 0; i < HASH_SIZE; i++) {
        HashEntry *e = hash_table[i];
        while (e) { HashEntry *next = e->next; free(e); e = next; }
    }
    for (int j = 0; j < query_sent.word_count; j++) free(query_sent.words[j]);
    free(query_sent.words);

    return 0;
}
```

- [ ] **Step 2: Compile**

Run: `gcc -std=c99 -O2 -lm retriever.c -o retriever`
Expected: no errors, no warnings

- [ ] **Step 3: Test with sample input**

Create test input file and run:

```bash
echo "How can we evaluate or test the robustness of code generation models?
0.6
3" | ./retriever
```

Expected output:
```
Evaluating the robustness of code generation is important for reliability.
Code generation models can translate natural language to source code.
Perturbations can be applied to the input prompts to test robustness.
```

- [ ] **Step 4: Commit**

```bash
git add retriever.c
git commit -m "feat: complete optimized retriever with dynamic alloc, hash dict, qsort"
```

---

### Task 10: Final Validation and Edge Cases

**Files:**
- Modify: `retriever.c` (if fixes needed)

- [ ] **Step 1: Test with edge case — empty document**

Create an empty `document.txt` and verify no crash.

- [ ] **Step 2: Test with K larger than sentence count**

Verify it outputs all sentences without crashing when K > sentence_count.

- [ ] **Step 3: Test with alpha = 0 (structure only) and alpha = 1 (semantics only)**

Verify results are consistent with expected behavior at boundary weights.

- [ ] **Step 4: Memory check (if valgrind available)**

Run: `valgrind --leak-check=full ./retriever < input.txt`
Expected: no memory errors (leaks are acceptable for submission but ideally zero)

- [ ] **Step 5: Final commit if any fixes were needed**

```bash
git add retriever.c
git commit -m "fix: address edge cases in retriever"
```
