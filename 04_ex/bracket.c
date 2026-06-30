#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    char val;
    int pos;
} bracket;

char queue[205];
int len = 0;
bracket stack[100000];
int top = 0;
int filesize;
char* content;

int main() {
    FILE *fin;
    fin = fopen("example.c", "r");

    fseek(fin, 0, SEEK_END);
    filesize = ftell(fin);
    rewind(fin);
    
    content = (char *)malloc(filesize + 1);
    fread(content, 1, filesize, fin);
    content[filesize] = '\0';
    fclose(fin);
    
    int i = 0, line = 1;
    while(i < filesize) {
        if(i < filesize - 1 && content[i] == '/' && content[i + 1] == '/') {
            i += 2;
            while(i < filesize && content[i] != '\n') i++;
        }else if(i < filesize - 1 && content[i] == '/' && content[i + 1] == '*') {
            i += 2;
            while(i < filesize - 1 && !(content[i] == '*' && content[i + 1] == '/')) {
                if(content[i] == '\n') line++;
                i++;
            }

        }else if(content[i] == '\'') {
            i++;
            while(i < filesize && content[i] != '\'') i++;
        }else if(content[i] == '\"') {
            i++;
            while(i < filesize && content[i] != '\"') i++;

        }else if(content[i] == '{' || content[i] == '}' || content[i] == '(' || content[i] == ')') {
            char tmp = content[i];
            queue[len++] = tmp;

            if(tmp == '{' && top > 0 && stack[top - 1].val == '(') {
                printf("without maching '(' at line %d", stack[top - 1].pos);
                return 0;
            }

            if(tmp == ')' || tmp == '}') {
                if(top == 0) {
                    printf("without maching \'%c\' at line %d", tmp, line);
                    return 0;
                }else {
                    char cur = stack[top - 1].val;
                    if((cur == '(' && tmp == '}') || (cur == '{' && tmp == ')')) {
                        printf("without maching \'%c\' at line %d", tmp, line);
                        return 0;
                    }else {
                        top--;
                    }
                }
            }else {
                stack[top].val = tmp;
                stack[top++].pos = line;
            }
        }
        if(i < filesize && content[i] == '\n') line++;
        i++;
    }

    if(top > 0) {
        printf("without maching \'%c\' at line %d", stack[top - 1].val, stack[top - 1].pos);
        return 0;
    }

    printf("%s", queue);
    return 0;
}