#include <stdio.h>
#include <string.h>

#define MAXL 600
#define MAXOP 1000

typedef struct {
    int type;
    int pos;
    char str[MAXL];
} Operation;

char text[MAXL];
int tlen;

Operation stack[MAXOP];
int top = 0;

void do_insert(int pos, const char *s) {
    int len = strlen(s);

    memmove(text + pos + len, text + pos, tlen - pos + 1);
    memcpy(text + pos, s, len);

    tlen += len;
}

void do_delete(int pos, int n) {
    if (tlen - pos < n) {
        n = tlen - pos;
    }

    memmove(text + pos, text + pos + n, tlen - pos - n + 1);
    tlen -= n;
}

int main() {
    fgets(text, MAXL, stdin);
    text[strcspn(text, "\n")] = '\0';
    tlen = strlen(text);

    int n;
    scanf("%d", &n);

    for (int i = 0; i < n; i++) {
        scanf("%d %d %s", &stack[top].type, &stack[top].pos, stack[top].str);
        top++;
    }

    int op;

    while (scanf("%d", &op) == 1 && op != -1) {
        if (op == 1) {
            int pos;
            char s[MAXL];

            scanf("%d %s", &pos, s);

            do_insert(pos, s);

            stack[top].type = 1;
            stack[top].pos = pos;
            strcpy(stack[top].str, s);
            top++;
        } else if (op == 2) {
            int pos, num;
            char deleted[MAXL];

            scanf("%d %d", &pos, &num);

            if (tlen - pos < num) {
                num = tlen - pos;
            }

            strncpy(deleted, text + pos, num);
            deleted[num] = '\0';

            do_delete(pos, num);

            stack[top].type = 2;
            stack[top].pos = pos;
            strcpy(stack[top].str, deleted);
            top++;
        } else if (op == 3) {
            if (top > 0) {
                top--;

                if (stack[top].type == 1) {
                    do_delete(stack[top].pos, strlen(stack[top].str));
                } else if (stack[top].type == 2) {
                    do_insert(stack[top].pos, stack[top].str);
                }
            }
        }
    }

    printf("%s", text);

    return 0;
}