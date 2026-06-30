#include <stdio.h>
#include <string.h>
#include <stdlib.h>
typedef struct {
    int val;
    int exp;
    int next;
} node;

node form[1000005];
int free_head = 0;
int res = 0;

void del_nextnode(int cur) {
    int tmp = form[cur].next;
    form[cur].next = form[form[cur].next].next;
    form[tmp].next = free_head;
    free_head = tmp;
}

void add_nextnode(int a, int b, int cur) {
    int tmp = form[cur].next;
    form[free_head].val = a; form[free_head].exp = b;
    form[cur].next = free_head;
    free_head = form[free_head].next;
    form[form[cur].next].next = tmp;
}

int main() {
    for(int i = 0; i < 1000000; i++) {
        form[i].next = i + 1;
    }

    int a, b;
    scanf("%d%d", &a, &b);

    int dummyhead = 0;
    form[1].val = a; form[1].exp = b;
    form[1].next = -1;
    free_head = 2;

    scanf("%d%d", &a, &b);
    while(a != 0 || b != -1) {
        int cur = dummyhead, flag = 0;
        while(form[cur].next != -1) {
            int next = form[cur].next;
            int exp = form[next].exp;
            res++;
            if(exp == b) {
                flag = 1;
                form[next].val += a;
                if(form[next].val == 0) {
                    del_nextnode(cur);
                }
                break;
            }else if(exp < b) {
                flag = 1;
                add_nextnode(a, b, cur);
                break;
            }else {
                cur = next;
            }
        }

        if(flag == 0) {
            form[free_head].val = a; form[free_head].exp = b;
            form[cur].next = free_head;
            free_head = form[free_head].next;
            form[form[cur].next].next = -1;
        }

        scanf("%d%d", &a, &b);
    }

    int cur = form[dummyhead].next;
    while(cur != -1) {
        printf("%d %d\n", form[cur].val, form[cur].exp);
        cur = form[cur].next;
    }
    printf("%d", res);
    return 0;
}