#include <stdio.h>
#include <string.h>
#include <stdlib.h>

int mem[105][2];
int cnt = 0;

int structcmp(const void *a, const void *b) {
    int *x = (int *)a;
    int *y = (int *)b;
    if(x[0] < y[0]) return -1;
    if(x[0] > y[0]) return 1;
    return 0;
}

int main() {
    int n;
    scanf("%d", &n);

    for(int i = 0; i < n; i++) {
        int left, right;
        scanf("%d%d", &left, &right);

        int flag = 0;
        for(int j = 0; j < cnt; j++) {
            if(mem[j][0] == right + 1) {
                flag = 1;
                mem[j][0] = left;
                break;
            } else if(mem[i][1] == left - 1) {
                flag = 1;
                mem[j][1] = right;
                break;
            }
        }

        if(flag == 0) {
            mem[cnt][0] = left;
            mem[cnt][1] = right;
            cnt++;
        }
    }
    
    qsort(mem, cnt, sizeof(int[2]), structcmp);

    for(int i = 0; i < cnt; i++) {
        printf("%d %d\n", mem[i][0], mem[i][1]);
    }
    return 0;
}