#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

char carName[500][12];
int totalCnt = 0;

int findCar(char* target) {
    for(int i = 0; i < totalCnt; i++) {
        if(strcmp(carName[i], target) == 0) {
            return i;
        }
    }
    
    return -1;
}

int stack[105];
int top = 0;
int volume = -1;
int inStack[500] = {0};

int outCnt = 0;

void addCar(char* target) {
    strcpy(carName[totalCnt], target);
    stack[top++] = totalCnt;
    inStack[totalCnt] = 1;
    totalCnt++;
}

void delCar(int id) {
    int pos = 0;
    for(int i = 0; i < top; i++) {
        if(stack[i] == id) {
            pos = i;
            break;
        }
    }

    outCnt += top - pos;

    for(int i = pos; i < top; i++) {
        stack[i] = stack[i + 1];
    }

    top--;
    inStack[id] = 0;
}

int main() {

    char str[12];
    int op;

    scanf("%d%d", &volume, &op);
    while(op != -1) {
        scanf("%s", str);
        if(op == 1 && top < volume) {
            addCar(str);
        } else {
            int id = findCar(str);
            if(id != -1 && inStack[id]) {
                delCar(id);
            }
        }

        scanf("%d", &op);
    }
    
    printf("%d\n", outCnt);
    for(int i = top - 1; i >= 0; i--) {
        printf("%s\n", carName[stack[i]]);
    }
    return 0;
}