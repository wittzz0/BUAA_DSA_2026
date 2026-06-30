#include <stdio.h>
#include <math.h>
#include <string.h>
#include <ctype.h>
#include <stdlib.h>

char s[205];
char name[55][40];
int cnt = 0;
char tmp[40];

int isname(char x) {
    if(isalpha(x) || x == '_' || isdigit(x)) return 1;
    return 0;
}

int main(){
    fgets(s, 205, stdin);
    int len = strlen(s);
    int j = 0, i = 0;
    while(i < len) {
        while(i < len && isname(s[i]) == 0) { i++; j++;}
        int flag = 0;
        while(i < len && isname(s[i])) {
            if(isalpha(s[i])) flag = 1;
            i++;
        }
        if(i > j && flag) {
            for(int k = 0; k < 40; k++) tmp[k] = '\0';
            strncpy(tmp, s + j, i - j);
            int pos = 0;
            while(pos < cnt && strcmp(name[pos], tmp) != 0) pos++;
            if(pos == cnt) cnt++;
            strcpy(name[pos], tmp);
        }
        j = i;
    }

    qsort(name, cnt, sizeof(char[40]), strcmp);

    for(int i = 0; i < cnt; i++) {
        printf("%s ", name[i]);
    }
    return 0;
}