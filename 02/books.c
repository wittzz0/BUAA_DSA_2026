#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MAX_BOOKS 500

typedef struct {
    char title[51];
    char author[21];
    char publisher[31];
    char date[11];
} Book;
Book books[MAX_BOOKS];
int bookCount = 0;

int cmpBook(const void *a, const void *b) {
    return strcmp(((Book *)a)->title, ((Book *)b)->title);
}

void loadBooks(const char *filename) {
    FILE *fp = fopen(filename, "r");
    if (fp == NULL) {
        return;
    }
    while (bookCount < MAX_BOOKS &&
           fscanf(fp, "%50s %20s %30s %10s",
                  books[bookCount].title,
                  books[bookCount].author,
                  books[bookCount].publisher,
                  books[bookCount].date) == 4) {
        bookCount++;
    }
    fclose(fp);
    qsort(books, bookCount, sizeof(Book), cmpBook);
}

/* 插入一本新书，保持有序 */
void insertBook(Book newBook) {
    if (bookCount >= MAX_BOOKS) return;
    int pos = 0;
    while (pos < bookCount && strcmp(books[pos].title, newBook.title) < 0) {
        pos++;
    }
    for (int i = bookCount; i > pos; i--) {
        books[i] = books[i - 1];
    }
    books[pos] = newBook;
    bookCount++;
}

void findBooks(const char *key) {
    for (int i = 0; i < bookCount; i++) {
        if (strstr(books[i].title, key) != NULL) {
            printf("%-50s%-20s%-30s%-10s\n",
                   books[i].title,
                   books[i].author,
                   books[i].publisher,
                   books[i].date);
        }
    }
}

void deleteBooks(const char *key) {
    int j = 0;
    for (int i = 0; i < bookCount; i++) {
        if (strstr(books[i].title, key) == NULL) {
            books[j++] = books[i];
        }
    }
    bookCount = j;
}

void saveBooks(const char *filename) {
    FILE *fp = fopen(filename, "w");
    if (fp == NULL) return;
    for (int i = 0; i < bookCount; i++) {
        fprintf(fp, "%-50s%-20s%-30s%-10s\n",
                books[i].title,
                books[i].author,
                books[i].publisher,
                books[i].date);
    }
    fclose(fp);
}

int main() {
    int op;
    char key[51];
    Book newBook;
    loadBooks("books.txt");
    while (scanf("%d", &op) == 1) {
        if (op == 0) {
            saveBooks("ordered.txt");
            break;
        } else if (op == 1) {
            scanf("%50s %20s %30s %10s",
                  newBook.title,
                  newBook.author,
                  newBook.publisher,
                  newBook.date);
            insertBook(newBook);
        } else if (op == 2) {
            scanf("%50s", key);
            findBooks(key);
        } else if (op == 3) {
            scanf("%50s", key);
            deleteBooks(key);
        }
    }
    return 0;
}