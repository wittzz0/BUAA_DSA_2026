# Repository Guidelines

## Project Structure & Module Organization

This repository is a single-file C retrieval optimization project. The active implementation is `retriever.c`; `test_retriever.c` contains correctness checks and a simpler reference-style implementation. Runtime inputs live at the repository root: `document.txt`, `stopList.txt`, and `question.txt`. Historical experiments are kept in `archived/`, while compiled binaries and older outputs are in `output/` and root-level `*.exe` files. Planning and design notes live under `docs/superpowers/`.

## Build, Test, and Development Commands

Use GCC from a POSIX-compatible environment, because `retriever.c` uses headers such as `sys/mman.h`, `fcntl.h`, and `unistd.h`.

```bash
gcc -O2 -o retriever.exe retriever.c -lm
gcc -O2 -o test_retriever.exe test_retriever.c -lm
./test_retriever.exe
echo "query\n0.6\n3" | ./retriever.exe
```

The first command builds the optimized retriever. The second and third build and run the correctness test program. The final command runs the retriever with a query, alpha value, and top-k value from stdin.

## Coding Style & Naming Conventions

Keep the implementation in C and follow the existing compact, performance-oriented style. Use 4-space indentation, `static` helpers for file-local functions, uppercase names for constants and macros, and lowercase snake_case for functions and variables. Avoid unrelated refactors in `retriever.c`; performance-sensitive changes should preserve the documented tokenization, stopword, scoring, and tie-breaking behavior.

## Testing Guidelines

Run `./test_retriever.exe` after any behavioral change. When optimizing, also run the compiled retriever against `document.txt` and `stopList.txt` with representative queries, then record meaningful timing changes in `time.md`. Add new focused assertions to `test_retriever.c` when changing parsing, normalization, cosine scoring, or result ordering.

## Commit & Pull Request Guidelines

No Git history is present in this checkout, so no repository-specific commit convention can be inferred. Use concise, imperative commit messages when contributing, for example `perf: reduce sparse scoring allocations` or `fix: preserve query dictionary behavior`. Pull requests should describe the algorithmic change, list correctness and timing commands run, and call out any platform or compiler assumptions.

## Agent-Specific Instructions

Treat generated binaries as build artifacts unless explicitly asked to compare them. Prefer editing `retriever.c` or `test_retriever.c`; use `archived/` for reference only. Do not change problem inputs unless the task specifically requires it.

可执行文件全部放在 /output 中； 尚未提交测试的程序放在根目录下； 已经提交测试的程序放在 /archived 中。
