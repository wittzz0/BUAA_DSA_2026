#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>
#include <math.h>

typedef struct Product {
    char name[100];
    int pass, total;
    int rate;
} Product;

Product prod[505];
int prodCnt = 0;

int findProd(char* name) {
    for(int i = 0; i < prodCnt; i++) {
        if(strcmp(prod[i].name, name) == 0) {
            return i;
        }
    }

    strcpy(prod[prodCnt].name, name);
    prod[prodCnt].pass = 0;
    prod[prodCnt].total = 0;
    prod[prodCnt].rate = -1;
    return prodCnt++;
}

int structcmp(const void *a, const void *b) {
    const Product *x = (const Product *)a;
    const Product *y = (const Product *)b;

    if(x->rate == y->rate) return strcmp(x->name, y->name);
    return x->rate > y->rate ? -1 : 1;
}

int main() {

    int n;
    char str[100];
    int pass, unpass;
    scanf("%d", &n);
    
    for(int i = 0; i < n; i++) {
        scanf("%s %d%d", str, &pass, &unpass);

        int id = findProd(str);
        prod[id].pass += pass;
        prod[id].total += pass + unpass;
        prod[id].rate = (int)((double)prod[id].pass / (double)prod[id].total * 100);
    }
    
    qsort(prod, prodCnt, sizeof(Product), structcmp);

    for(int i = 0; i < prodCnt; i++) {
        printf("%s %d %d%c\n", prod[i].name, prod[i].total, prod[i].rate, '\%');
    }
    return 0;
}