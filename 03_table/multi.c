#include <stdio.h>
#include <string.h>
#include <stdlib.h>

int a[1000][2], b[1000][2], c[100000][2];
int la, lb, lc;
char s[10000];

int cmp(const void* a,const void* b){
    int* x = (int*)a;
    int* y = (int*)b;
    if(x[0] > y[0]) return -1;
    if(x[0] < y[0]) return 1;
    return 0;
}

int main() {
    fgets(s, 10000, stdin);
    int i = 0;
    while(s[i] != '\n' && s[i] != '\0') {
        int tmp1 = 0, tmp0 = 0;
        while(s[i] != ' ') tmp1 = tmp1 * 10 + (s[i++] - '0');
        i++;
        while(s[i] != '\n' && s[i] != ' ') tmp0 = tmp0 * 10 + (s[i++] - '0');
        a[la][0] = tmp0, a[la++][1] = tmp1;
        i++;
    }

    fgets(s, 10000, stdin);
    i = 0;
    while(s[i] != '\n' && s[i] != '\0') {
        int tmp1 = 0, tmp0 = 0;
        while(s[i] != ' ') tmp1 = tmp1 * 10 + (s[i++] - '0');
        i++;
        while(s[i] != '\n' && s[i] != ' ') tmp0 = tmp0 * 10 + (s[i++] - '0');
        b[lb][0] = tmp0, b[lb++][1] = tmp1;
        i++;
    }

    for(i = 0; i < la; i++) {
        for(int j = 0; j < lb; j++) {
            int res0 = a[i][0] + b[j][0], res1 = a[i][1] * b[j][1];
            c[lc][0] = res0, c[lc++][1] = res1;
        }
    }
    
    qsort(c, lc, sizeof(int[2]), cmp);

    i = 0;
    while(i < lc) {
        int cur0 = c[i][0], cur1 = 0;
        while(i < lc && c[i][0] == cur0)
            cur1 += c[i++][1];
        printf("%d %d ", cur1, cur0);
    }
    return 0;
}