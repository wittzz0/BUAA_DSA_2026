#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct node {
        int n;
        struct node *link;
};

void print1(int x){
    char s[30];
    sprintf(s, "%d", n);
    int len = strlen(s);
    for (int i = 0; i < len; i++) {
        printf("%c", s[i]);
        if ((len - i - 1) % 3 == 0 && i != len - 1) {
            printf(",");
        }
    }
    printf(" ");
}

int main()
{
    int n;
    struct node *list=NULL, *tail, *q;
    char* s;
    
    scanf("%d",&n);
    while(n!=-1){
        q = (struct node *)malloc(sizeof(struct node));
        q->n = n; 
        q->link = NULL;
        
        if(list == NULL)
            list = q;
        else 
            tail->link = q;
        tail=q;
        
        scanf("%d",&n);
    }

    struct node*  = list;
    while(cur -> link != NULL) {
        s = (char*)malloc(30);
        sprintf(s, "%d", cur -> n);

        int len = 0;
        while(s[len] != '\0') len++;

        for (int i = 0; i < len; i++) {
            printf("%c", s[i]);
            if ((len - i - 1) % 3 == 0 && i != len - 1) {
                printf(",");
            }
        }
        free(s);
        printf(" ");

        struct node* tmp = cur;
        cur = cur -> link;
        free(tmp);
    }

    return 0;
} 