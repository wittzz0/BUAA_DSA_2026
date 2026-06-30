# Retriever.c Optimization Design

## Problem

The current `retriever.c` uses static arrays with compile-time sizes (e.g., `double sem_vectors[1000][50000]` ~400MB), linear dictionary lookup O(n), and bubble sort O(n^2). These must be optimized for potentially large data scale.

## Approach: Hash Dictionary + Dynamic Dense Vectors (Plan C)

### 1. Hash Table for Dictionary

Replace linear scan `find_in_dict()` with a chained hash table.

- Hash function: djb2
- Table size: next prime above `capacity * 2`
- Collision resolution: separate chaining (linked list per bucket)
- Interface: `dict_lookup(word)` returns index or -1, `dict_insert(word)` returns index

### 2. Dynamic Memory Allocation

All major data structures allocated on the heap based on actual sizes:

```c
typedef struct HashEntry {
    char *word;
    int index;
    struct HashEntry *next;
} HashEntry;

typedef struct {
    char *original;       // raw sentence text
    char **words;         // valid tokens (post stopword removal)
    int word_count;
    double *sem_vec;      // [dict_size] TF vector
    double *sem_norm;     // [dict_size] L2-normalized
    double struct_vec[7]; // structural feature vector
    double struct_norm[7];// min-max normalized
} Sentence;
```

- Sentences stored in a dynamically grown array (realloc as needed)
- Each sentence's `words` array is malloc'd to exact size
- Semantic vectors allocated after dict_size is known: `malloc(dict_size * sizeof(double))`

### 3. Sorting

Replace bubble sort with `qsort()`. Comparator:
1. Descending by hybrid score
2. Ties broken by original sentence index (ascending)

### 4. Stopword Lookup

Keep binary search (already O(log n), stopwords are pre-sorted).

### 5. Unchanged Components

- Sentence splitting logic (split on `.?!\n`)
- Tokenization rules (isspace/ispunct as separators, single quote exception)
- Structural vector computation (7 dimensions)
- L2 normalization for semantic vectors
- Min-Max normalization for structural vectors
- Cosine similarity formula
- Hybrid score fusion: `alpha * sem + (1-alpha) * struct`

### 6. Complexity Analysis

| Operation | Before | After |
|-----------|--------|-------|
| Dict lookup | O(dict_size) | O(1) average |
| Space (semantic vecs) | 400MB static | O(n * dict_size) heap |
| Sorting | O(n^2) bubble | O(n log n) qsort |
| Total time | O(n * dict_size^2) | O(n * dict_size) |

### 7. Implementation Notes

- Single C file, standard C99
- No external libraries beyond standard (stdio, stdlib, string, ctype, math)
- Document read via fread into dynamically sized buffer
- Stopwords file read with dynamic array (realloc)
- All malloc'd memory freed at end (good practice, not strictly required for short-lived program)
