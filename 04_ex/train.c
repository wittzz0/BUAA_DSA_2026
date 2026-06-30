#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    char name[21];
    int dis;
}destination;

typedef struct {
    int id;
    int dis;
}wagon;

wagon train[55];
int total = 0, des_n = 0;
destination des[55];
char str[21];
int stack[55];
int top = 0;
int res[55];

void del(int pos) {
    total--;
    for(int i = pos; i < total; i++) {
        stack[i] = stack[i + 1];
    }
}

int main() {
    scanf("%d", &des_n);
    for(int i = 0; i < des_n; i++) {
        scanf("%s %d", des[i].name, &des[i].dis);
    }
    
    scanf("%d", &total);
    for(int i = 0; i < total; i++) {
        scanf("%d %s", &train[i].id, str);

        int j = 0;
        while(j < des_n && strcmp(des[j].name, str) != 0) j++;
        train[i].dis = des[j].dis;

        stack[total - i -1] = i;
    }

    int cnt_push = 0;
    while(total > 0) {
        int pos = -1, maxd = -1;
        for(int i = 0; i < total; i++) {
            if(train[stack[i]].dis >= maxd) {
                pos = i; 
                maxd = train[stack[i]].dis;
            }
        }

        cnt_push += pos == total - 1 ? 1 : total - pos + 1;
        printf("%04d ", train[stack[pos]].id);
        del(pos);
    }
    printf("\n%d", cnt_push);
    return 0;
}