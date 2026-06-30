#include <stdio.h>

int main() {
    char key[55];
    char dic[26];
    int used[26] = {0};
    int i, j = 0;

    if (scanf("%54s", key) != 1) {
        return 1;
    }

    FILE *fin = fopen("encrypt.txt", "r");
    FILE *fout = fopen("output.txt", "w");

    if (fin == NULL || fout == NULL) {
        return 1;
    }

    for (i = 0; key[i] != '\0'; i++) {
        int idx = key[i] - 'a';
        if (!used[idx]) {
            dic[j++] = key[i];
            used[idx] = 1;
        }
    }

    for (i = 25; i >= 0; i--) {
        if (!used[i]) {
            dic[j++] = 'a' + i;
        }
    }

    int ch;
    while ((ch = fgetc(fin)) != EOF) {
        if (ch >= 'a' && ch <= 'z') {
            fputc(dic[ch - 'a'], fout);
        } else {
            fputc(ch, fout);
        }
    }

    fclose(fin);
    fclose(fout);
    return 0;
}