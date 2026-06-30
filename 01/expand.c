#include <stdio.h>
#include <string.h>
#include <ctype.h>
char str[1000000];
int main(){
    fgets(str, 1000000, stdin);
    int i = 0;
    while(str[i] != '\0'){
        if(str[i] == '-' && i > 0){
            char a = str[i-1], b = str[i+1];
            if(a <= b && ((islower(a) && islower(b)) || (isdigit(a) && isdigit(b)) || (isupper(a) && isupper(b)))){
                for(char j = a + 1; j < b; j++) printf("%c", j);
            }else{
                printf("-");
            }
        }else{
            printf("%c", str[i]);
        }
        i++;
    }
    return 0;
}