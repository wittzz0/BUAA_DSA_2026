#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>

typedef struct {
    int vol, add, last, next;
} node;
node sys[1000];

int main() {

    int n;
    scanf("%d",&n);
    for(int i = 1; i <= n; i++) {
        scanf("%d %d", &sys[i].add, &sys[i].vol);
        sys[i].last = i - 1, sys[i].next = i + 1;
    }
    sys[n].next = 1; sys[1].last = n;

    int req, cur = 1;
    scanf("%d", &req);
    while(req != -1) {

        int res = -1, min = INT_MAX;
        for(int i = 0; i < n; i++) {
            if(sys[cur].vol >= req) {
                res = cur;
                break;
            }
            cur = sys[cur].next;
        }

        if(res != -1) {
            if(sys[res].vol == req) {
                sys[sys[res].next].last = sys[res].last;
                sys[sys[res].last].next = sys[res].next;
                cur = sys[res].next;
                n--;
            }else {
                sys[res].vol -= req;
                cur = res;
            }
        }

        scanf("%d", &req);
    }

    for(int i = 1; i <= n; i++) {
        printf("%d %d\n", sys[cur].add, sys[cur].vol);
        cur = sys[cur].next;
    }
    return 0;
}