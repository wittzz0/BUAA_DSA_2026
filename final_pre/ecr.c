#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    char id[5];
    int tprice;
    int pcs;
} Dish;

Dish dish[105];
int newsIdx = 0, total = 0;

void orderDish(char id[], int num, int singlePrice) {
    int i = 0;
    while(i < newsIdx && strcmp(dish[i].id, id) != 0) i++;
    if(i == newsIdx) {
        strcpy(dish[newsIdx].id, id);
        dish[newsIdx].tprice = 0;
        dish[newsIdx].pcs = 0;
        newsIdx++;
    }

    dish[i].pcs += num;
    dish[i].tprice += num * singlePrice;
    total += num * singlePrice;
}

int structcmp(const void *a, const void *b) {
    const Dish *x = (const Dish *)a;
    const Dish *y = (const Dish *)b;
    if(x->tprice == y->tprice) return x->pcs > y->pcs;
    else return x->tprice > y->tprice;
}

int main() {
    int n;
    scanf("%d", &n);
    
    int desk, num, price;
    char dishId[5];
    for(int i = 0; i < n; i++) {
        strcpy(dishId, "\0");
        scanf("%d%s%d%d", &desk, dishId, &num, &price);
        dishId[4] = '\0';
        orderDish(dishId, num, price);
    }

    qsort(dish, newsIdx, sizeof(Dish), structcmp);

    for(int i = 0; i < newsIdx; i++) {
        printf("%s %d %d\n", dish[i].id, dish[i].pcs, dish[i].tprice);
    }
    printf("%d", total);
    return 0;
}