#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

char str[205];
void rev(int start, int end) {
    for(int i = start, j = end; i < j; i++, j--) {
        char tmp = str[i];
        str[i] = str[j];
        str[j] = tmp;
    }
}
int main() {

    fgets(str, 205, stdin);
    int i = 0; 
    while(str[i] != '\n') {
        while(str[i] != '\n' && !isdigit(str[i]) && !isalpha(str[i])) i++;
        if(isdigit(str[i])) {
            int j = i;
            while(str[i] != '\n' && isdigit(str[i])) i++;
            rev(j, i - 1);
        }else if(isalpha(str[i])) {
            int j = i;
            while(str[i] != '\n' && isalpha(str[i])) i++;
            rev(j, i - 1);
        }
    }

    printf("%s", str);
    return 0;
}