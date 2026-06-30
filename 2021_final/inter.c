#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

typedef struct variable {
    double val;
    char name[30];
} variable;

variable var[200];
int varCnt;

int findVar(char* str, int left, int right) {
    char* name = (char *)malloc(right - left + 2);
    memcpy(name, str + left, right - left + 1);
    name[right - left + 1] = '\0';

    for(int i = 0; i < varCnt; i++) {
        if(strcmp(var[i].name, name) == 0)
            return i;
    }

    strcpy(var[varCnt].name, name);
    var[varCnt].val = 0;
    return varCnt++;
}

double numStack[100];
int numTop = 0;
char opStack[100];
int opTop = 0;

void calc() {
    char op = opStack[--opTop];
    double b = numStack[--numTop];
    double a = numStack[--numTop];

    double res = 0;
    if(op == '+') res = a + b;
    else if(op == '-') res = a - b;
    else if(op == '*') res = a * b;
    else res = a / b;

    numStack[numTop++] = res;
}

int opCmp(char a, char b) {
    int x = (a == '+' || a == '-') ? 1 : 2;
    int y = (b == '+' || b == '-') ? 1 : 2;
    return x >= y;
}

double expCalc(char* exp, int left, int right) {
    numTop = 0, opTop = 0;

    int i = left;
    while(i <= right) {
        if(exp[i] == '(') {
            opStack[opTop++] = '(';
        } else if(exp[i] == ')') {
            while(opTop > 0 && opStack[opTop - 1] != '(') {
                calc();
            }
            opTop--;
        } else if(isalpha(exp[i])) {
            int j = i;
            while(i <= right && isalpha(exp[i])) i++;

            numStack[numTop++] = var[findVar(exp, j, --i)].val;
        } else if (isdigit(exp[i])) {
            int tmp = 0;
            while(i <= right && isdigit(exp[i])) {
                tmp = tmp * 10 + (exp[i] - '0');
                i++;
            }

            numStack[numTop++] = (double)tmp;
            i--;
        } else {
            while(opTop > 0 && opStack[opTop - 1] != '(' && opCmp(opStack[opTop - 1], exp[i])) calc();
            opStack[opTop++] = exp[i];
        }
        i++;
    }

    while(opTop > 0) {
        calc();
    }

    return numStack[0];
}

char buf[205];

int getType(char* exp) {
    char tmp[201];
    sscanf(exp, "%s", tmp);

    if(strcmp("exit", tmp) == 0) return 3;
    if(strcmp("print", tmp) == 0) return 2;
    return 1;
}

int main() {

    fgets(buf, 201, stdin);
    int type = getType(buf), len = strlen(buf);
    buf[len - 1] = '\0';

    while(type != 3) {
        if(type == 1) {
            int pos = 0;
            while(buf[pos] != '=') pos++;

            var[findVar(buf, 0, pos - 1)].val = expCalc(buf, pos + 1, len - 1);
        } else if(type == 2) {
            int i = 6;
            while(i < len) {
                if(isalpha(buf[i])) {
                    int j = i;
                    while(i < len && isalpha(buf[i])) i++;

                    printf("%.2lf ", var[findVar(buf, j, i - 1)].val);
                } else {
                    i++;
                }
            }
            printf("\n");
        }

        fgets(buf, 201, stdin);
        type = getType(buf);
        len = strlen(buf);
        buf[len - 1] = '\0';
    }
    
    return 0;
}