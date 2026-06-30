#include <stdio.h>
#include <string.h>
#include <stdlib.h>

char str[1000];
int main(){
    gets(str);
    int len = strlen(str);
    
    int dot = 0;
    while(dot < len && str[dot] != '.') dot++;

    int num = 0;
    while(num < len && (str[num] == '0' || str[num] == '.')) num++;

    if(num == len - 1) printf("%c", str[num]);
    else printf("%c.", str[num]);
    int i = num + 1;
    while(i < len){
        if(str[i] != '.') printf("%c", str[i]);
        i++;
    }

    int exp = dot - num - 1;
    if(exp < 0) exp++;
    printf("e%d", exp);
    return 0;
}