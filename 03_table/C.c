#include <stdio.h>
#include <stdlib.h>
struct node {
    int n;
    struct node *link;
};

int main()
{
    int n;
    struct node *list=NULL, *tail, *q;
    
    scanf("%d",&n);
    while(n!=-1){
        q = (struct node *)malloc(sizeof(struct node));
        q->n = n; 
        q->link = list;
        if(list==NULL) 
            list=q;
        else
            tail->link=q;
        tail=q;                
        scanf("%d",&n);
    }

    tail -> link = list;
    struct node * cur = (struct node *)malloc(sizeof(struct node));
    cur = tail;
    if(cur == list) {
        printf("%d", cur -> n);
        return 0;
    }
    while(cur -> link != cur) {
        printf("%d ", cur -> link -> n);

        struct node * tmp = (struct node *)malloc(sizeof(struct node));
        tmp = cur -> link;
        cur -> link = cur -> link -> link;
        free(tmp);

        cur = cur -> link;
    }
    printf("%d", cur -> n);
    free(cur);
    return 0;
} 
