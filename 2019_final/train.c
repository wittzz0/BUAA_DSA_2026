#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    char name[22];
    int dis;
} Des;

Des site[55];
int desCnt = 0;

int dis[55]; // 车厢对应的里程
char trainName[55][5];
int stack[55];
int top = 0;

int resTrain[55];

char str[25];

int findDes(char* targetDes) {
    for(int i = 0; i < desCnt; i++) {
        if(strcmp(site[i].name, targetDes) == 0) {
            return i;
        }
    }
    return -1;
}

void stackDel(int id) {
    for(int i = id; i < top; i++) {
        stack[i] = stack[i + 1];
    }
    top--;
}

int main() {

    scanf("%d", &desCnt);
    
    for(int i = 0; i < desCnt; i++) {
        scanf("%s%d", site[i].name, &site[i].dis);
    }
    
    int n;
    scanf("%d", &n);

    for(int i = 0; i < n; i++) {
        scanf("%s%s", trainName[i], str);
        dis[i] = site[findDes(str)].dis;
        stack[n - i - 1] = i;
    }

    int resCnt = 0;
    top = n;

    for(int i = 0; i < n; i++) {
        int pos = -1, maxDis = -INT_MAX;
        for(int j = 0; j < top; j++) {
            if(maxDis <= dis[stack[j]]) {
                pos = j; maxDis = dis[stack[j]];
            }
        }

        resTrain[i] = stack[pos];

        if(pos == top - 1) resCnt += 1;
        else resCnt += top - pos + 1;
        stackDel(pos);
    }

    for(int i = 0; i < n; i++) {
        printf("%s ", trainName[resTrain[i]]);
    }
    printf("\n%d", resCnt);
    return 0;
}