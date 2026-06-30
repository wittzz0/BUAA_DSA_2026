#include <stdio.h>
int fre[26];
int main(){
    char x;
    int m = 0;
    while(x = getchar()){
        if(x >= 'a' && x <= 'z'){
            fre[x - 'a']++;
            m = m < fre[x - 'a'] ? fre[x-'a'] : m;
        }
        else if(x == EOF) break;
    }
    for(int i = m; i > 0; i--){
        for(int j = 0; j < 26; j++){
            if(fre[j] >= i) printf("*");
            else printf(" ");
        }
        printf("\n");
    }
    for(char i = 'a'; i <= 'z'; i++) printf("%c", i);
    return 0;
}