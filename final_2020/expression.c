#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

typedef struct node {
    int type; // 1 sig 2 num
    int bracket;
    char sig;
    double num;
    struct node* left;
    struct node* right;
} node;

node* newNode(int type, char sig, double num) {
    node* ptr = (node*)malloc(sizeof(node));
    ptr->num = num;
    ptr->sig = sig;
    ptr->type = type;
    ptr->bracket = 0;
    ptr->left = NULL;
    ptr->right = NULL;
    return ptr;
}

int sigCmp(char a, char b) {
    int x = (a == '+' || a == '-') ? 1 : 2;
    int y = (b == '+' || b == '-') ? 1 : 2;
    if(x > y) return 1;
    if(x < y) return -1;
    return 0;
}

double calc(double a, double b, char sig) {
    if(sig == '+') return a + b;
    if(sig == '-') return a - b;
    if(sig == '*') return a * b;
    return a / b;
}

double treeVal(node* root) {
    if(root->type == 2) return root->num;
    return calc(treeVal(root->left), treeVal(root->right), root->sig);
}

void printExp(node* root) {
    if(root->type == 2) {
        printf("%d", (int)root->num);
        return;
    } else {
        if(root->bracket) { 
            printf("(");
            root->bracket = 0;
            printExp(root);
            printf(")");
        } else {
            printExp(root->left);
            printf("%c", root->sig);
            printExp(root->right);
        }
    }
}

char str[405];
node* stack[205];
int top = 0;

int main() {
    
    fgets(str, 401, stdin);
    int len = strlen(str);

    for(int i = 0; i < len; i++) {
        if(isdigit(str[i])) {
            int tmp = 0;
            while(i < len && isdigit(str[i])) {
                tmp = tmp * 10 + (str[i] - '0');
                i++;
            }
            node* newptr = newNode(2, '\0', (double)tmp);
            stack[top++] = newptr;
        } else if(str[i] == '+' || str[i] == '-' || str[i] == '*' || str[i] == '/') {
            node *right = stack[top - 1], *left = stack[top - 2];
            top -= 2;

            node *cur = newNode(1, str[i], 0);
            cur->left = left, cur->right = right;
            if(left->type == 1 && sigCmp(cur->sig, left->sig) > 0) left->bracket = 1;
            if(right->type == 1 && sigCmp(cur->sig, right->sig) >= 0) right->bracket = 1;

            stack[top++] = cur;
        }
    }

    int t;
    scanf("%d", &t);

    if(t == 2) {
        printExp(stack[0]);
        printf("\n");
    }

    printf("%.2lf", treeVal(stack[0]));

    return 0;
}