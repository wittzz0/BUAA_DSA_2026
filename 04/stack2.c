#include <stdio.h>
#include <string.h>
#include <stdlib.h>

int stack[300];
int tp = 0;
char func[105][25]; 
int cnt = 0;
int calls[105][15];
int call_cnt[105];

char s[1000];

int main() {
    int op;

    if (scanf("%d%s", &op, s) != 2) return 0;
    stack[tp++] = 0;
    strcpy(func[cnt++], s);

    while(tp) {
        scanf("%d", &op);

        if(op == 8) {
            scanf("%s", s);

            int idx = 0;
            while(idx < cnt && strcmp(s, func[idx]) != 0) idx++;
            if(idx == cnt) {
                strcpy(func[cnt++], s);
            }
            int caller = stack[tp - 1]; 

            int is_called = 0;
            for(int i = 0; i < call_cnt[caller]; i++) {
                if(calls[caller][i] == idx) {
                    is_called = 1;
                    break;
                }
            }
            
            if(!is_called) {
                calls[caller][call_cnt[caller]++] = idx;
            }
            stack[tp++] = idx;

        } else {
            tp--;
        }
    }

    for(int i = 0; i < cnt; i++) {
        if(call_cnt[i] > 0) { 
            printf("%s:", func[i]);
            for(int j = 0; j < call_cnt[i]; j++) {
                if(j > 0) printf(",");
                printf("%s", func[calls[i][j]]);
            }
            printf("\n");
        }
    }

    return 0;
}