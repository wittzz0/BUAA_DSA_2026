#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct node {
    int val, cnt;
    struct node* left;
    struct node* right;
} node;

node* newNode(int val) {
    node *tmp = (node *)malloc(sizeof(node));
    tmp->left = NULL;
    tmp->right = NULL;
    tmp->val = val;
    tmp->cnt = 1;
    return tmp;
}

int totalCnt = 0;

void addNode(int val, node* root) {
    node* cur = root;

    while(1) {
        totalCnt++;
        if(val > cur->val) {
            if(cur->right == NULL) {
                node* p = newNode(val);
                cur->right = p;
                break;
            } else {
                cur = cur->right;
            }
        } else if(val < cur->val) {
            if(cur->left == NULL) {
                node* p = newNode(val);
                cur->left = p;
                break;
            } else {
                cur = cur->left;
            }
        } else {
            cur->cnt++;
            break;
        }
    }
}

int maxCnt = -INT_MAX;
int curRoad[1000];
int resRoad[1000];

void findNode(int layer, node* cur) {
    curRoad[layer] = cur->val;

    if(cur->cnt > maxCnt) {
        maxCnt = cur->cnt;
        for(int i = 0; i <= layer; i++) {
            resRoad[i] = curRoad[i];
        }
    }

    if(cur->left != NULL) findNode(layer + 1, cur->left);
    if(cur->right != NULL) findNode(layer + 1, cur->right);
}

int main() {
    int n;
    scanf("%d", &n);
    
    int tmp;
    scanf("%d", &tmp);
    node* root = newNode(tmp);

    for(int i = 1; i < n; i++) {
        scanf("%d", &tmp);
        addNode(tmp, root);
    }
    
    findNode(0, root);

    printf("%d\n", totalCnt);
    for(int i = 0; resRoad[i] != 0; i++) {
        printf("%d ", resRoad[i]);
    }
    return 0;
}