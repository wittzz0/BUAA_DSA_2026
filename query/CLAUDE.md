# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Goal

This is a competitive programming / performance optimization project. The task is a vector-similarity-based document retrieval system (`retriever.c`) that must pass correctness tests and run within **0.08 seconds** (current: 0.199s). Correctness is 40% of the grade; performance is 60%.

## Build & Run

```bash
# Compile optimized retriever
gcc -O2 -o retriever.exe retriever.c -lm

# Run (reads document.txt and stopList.txt from CWD, query from stdin)
echo "How can we evaluate or test the robustness of code generation models?\n0.6\n3" | ./retriever.exe

# Compile and run correctness tests
gcc -O2 -o test_retriever.exe test_retriever.c -lm
./test_retriever.exe

# Time the program (goal: < 0.08s)
time echo "query\n0.6\n3" | ./retriever.exe
```

## Architecture (retriever.c)

Single-file C program. Key pipeline stages:

1. **Preprocessing**: Load stopwords (hash table, open addressing) → split document into sentences at `.?!\n` → tokenize each sentence (separator = whitespace/punct except `'`) → lowercase → filter stopwords
2. **Dictionary**: Hash table (chaining, djb2) maps words to integer indices in order of first appearance. Only document words are indexed; query words not in the dictionary are ignored.
3. **Semantic vectors**: Sparse TF vectors (sorted index/value arrays). L2-normalized per sentence.
4. **Structural vectors**: 7-dimensional dense vector (avg word length, variance, word count, avg vowel ratio, punct/upper/digit density). Min-max normalized per sentence.
5. **Scoring**: Sparse cosine (semantic) + dense cosine (structural), fused with weight α. Top-K via min-heap, then qsort for final output.

Memory: custom pool allocators for hash entries (`PoolBlock`) and strings (`StrPoolBlock`). Precomputed `char_flags[256]` lookup table replaces `isspace`/`ispunct`/etc.

## Performance Optimization Context

The bottleneck on large inputs is the scoring loop (sparse cosine over potentially thousands of sentences with large dictionaries). Key levers:
- Sparse vector representation avoids O(dict_size) per sentence
- Min-heap for Top-K avoids full sort
- Pool allocators reduce malloc overhead
- Precomputed char classification table

Target: further reduce from 0.199s to < 0.08s. Consider: SIMD, better memory layout, reducing allocations during tokenization, or algorithmic improvements to the cosine computation.

## Key Constraints from Problem Spec

- Apostrophe `'` is NOT a separator (e.g., "don't" stays as one token)
- Stopwords file is sorted (binary search is valid in test_retriever.c; main uses hash)
- Structural vector uses the **original** (pre-lowercase) sentence text for punct/upper/digit density
- Min-max normalization: if all 7 components are equal, output all zeros
- Tie-breaking: same score → earlier sentence index first
- Query words not in the global dictionary are excluded from semantic vector (dictionary is NOT updated for query)

## File Roles

- `retriever.c` — optimized solution (the file to improve)
- `test_retriever.c` — reference/naive implementation with assertions against known expected values from the problem statement
- `question.txt` — full problem description with worked example
- `document.txt` / `stopList.txt` — test input data
- `time.md` — tracks execution time of each version
