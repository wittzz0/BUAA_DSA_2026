#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>

#define MAXN 10000

typedef struct Node {
    int isOp;              // 1 表示运算符，0 表示操作数
    char op;
    int value;
    struct Node *left;
    struct Node *right;
} Node;

Node *newNumNode(int value) {
    Node *p = (Node *)malloc(sizeof(Node));
    p->isOp = 0;
    p->value = value;
    p->op = '\0';
    p->left = p->right = NULL;
    return p;
}

Node *newOpNode(char op, Node *left, Node *right) {
    Node *p = (Node *)malloc(sizeof(Node));
    p->isOp = 1;
    p->op = op;
    p->value = 0;
    p->left = left;
    p->right = right;
    return p;
}

int priority(char op) {
    if (op == '+' || op == '-') return 1;
    if (op == '*' || op == '/') return 2;
    return 0;
}

int isOperator(char c) {
    return c == '+' || c == '-' || c == '*' || c == '/';
}

void buildTreeOnce(char opStack[], int *opTop, Node *nodeStack[], int *nodeTop) {
    char op = opStack[--(*opTop)];

    Node *right = nodeStack[--(*nodeTop)];
    Node *left = nodeStack[--(*nodeTop)];

    nodeStack[(*nodeTop)++] = newOpNode(op, left, right);
}

int calculate(Node *root) {
    if (root == NULL) return 0;

    if (!root->isOp) {
        return root->value;
    }

    int a = calculate(root->left);
    int b = calculate(root->right);

    switch (root->op) {
        case '+': return a + b;
        case '-': return a - b;
        case '*': return a * b;
        case '/': return a / b;   // C 语言整数除法
    }

    return 0;
}

void printNode(Node *p, int *first) {
    if (p == NULL) return;

    if (!(*first)) {
        printf(" ");
    }

    if (p->isOp) {
        printf("%c", p->op);
    } else {
        printf("%d", p->value);
    }

    *first = 0;
}

void freeTree(Node *root) {
    if (root == NULL) return;
    freeTree(root->left);
    freeTree(root->right);
    free(root);
}

int main() {
    char expr[MAXN];
    int len = 0;
    int ch;

    while ((ch = getchar()) != EOF && ch != '=') {
        expr[len++] = (char)ch;
    }
    expr[len] = '\0';

    char opStack[MAXN];
    Node *nodeStack[MAXN];

    int opTop = 0;
    int nodeTop = 0;

    int i = 0;
    int expectOperand = 1;   // 用于判断正负号是否属于数字

    while (expr[i] != '\0') {
        if (isspace((unsigned char)expr[i])) {
            i++;
            continue;
        }

        // 处理整数，包括 +3、-3 这样的带符号整数
        if (isdigit((unsigned char)expr[i]) ||
            (expectOperand && (expr[i] == '+' || expr[i] == '-'))) {

            int sign = 1;

            if (expr[i] == '+' || expr[i] == '-') {
                int j = i + 1;
                while (isspace((unsigned char)expr[j])) {
                    j++;
                }

                if (isdigit((unsigned char)expr[j])) {
                    if (expr[i] == '-') sign = -1;
                    i = j;
                }
            }

            int num = 0;
            while (isdigit((unsigned char)expr[i])) {
                num = num * 10 + expr[i] - '0';
                i++;
            }

            nodeStack[nodeTop++] = newNumNode(sign * num);
            expectOperand = 0;
        }
        else if (expr[i] == '(') {
            opStack[opTop++] = expr[i];
            i++;
            expectOperand = 1;
        }
        else if (expr[i] == ')') {
            while (opTop > 0 && opStack[opTop - 1] != '(') {
                buildTreeOnce(opStack, &opTop, nodeStack, &nodeTop);
            }

            if (opTop > 0 && opStack[opTop - 1] == '(') {
                opTop--;
            }

            i++;
            expectOperand = 0;
        }
        else if (isOperator(expr[i])) {
            char op = expr[i];

            while (opTop > 0 &&
                   opStack[opTop - 1] != '(' &&
                   priority(opStack[opTop - 1]) >= priority(op)) {
                buildTreeOnce(opStack, &opTop, nodeStack, &nodeTop);
            }

            opStack[opTop++] = op;
            i++;
            expectOperand = 1;
        }
        else {
            i++;
        }
    }

    while (opTop > 0) {
        buildTreeOnce(opStack, &opTop, nodeStack, &nodeTop);
    }

    Node *root = nodeStack[0];

    int first = 1;
    printNode(root, &first);
    printNode(root->left, &first);
    printNode(root->right, &first);
    printf("\n");

    printf("%d\n", calculate(root));

    freeTree(root);

    return 0;
}