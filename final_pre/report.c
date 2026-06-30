#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    int time;
    char head[105];
} News;

News news[105];
int newsIdx = 0;
int stack[3][105];
int top[3];

void receiveNews(int type, int time, char head[]) {
    news[newsIdx].time = time;
    strcpy(news[newsIdx].head, head);

    int i = top[type];
    while(i > 0 && time < news[stack[type][i - 1]].time) i--;

    for(int j = top[type]; j > i; j--) {
        stack[type][j] = stack[type][j - 1];
    }
    stack[type][i] = newsIdx;
    
    newsIdx++;
    top[type]++;
}

void printNews(int n) {
    for(int it = 0; it < n; it++) {
        int cur = -1;
        char type = -1;
        int i = 0;
        for(i = 0; i < 3; i++) {
            if(top[i] > 0) {
                cur = stack[i][top[i] - 1];
                type = 'A' + i;

                printf("%c %d %s\n", type, news[cur].time, news[cur].head);

                top[i]--;
                break;
            }
        }
    }
}

int main() {
    char type;
    char head[105];
    int time;
    int rest = 0;

    type = getchar();
    while(type != 'E') {
        if(type == 'R') {
            int n;
            scanf("%d", &n);
            printNews(n);
            rest -= n;
        }else {
            scanf("%d%s", &time, head);
            receiveNews(type - 'A', time, head);
            rest++;
        }
        getchar();
        type = getchar();
    }

    printNews(rest);
    return 0;
}