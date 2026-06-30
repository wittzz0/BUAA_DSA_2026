#include <stdio.h>

int num1[1000], num2[1000], num3[1000];
void numclear(int a[]) {
	for (int i = 0; i < 1000; ++i) a[i] = 0;
}

void numread(int a[]) {
	static char s[1000];
	scanf("%s", s);
	
	numclear(a);
	int len = 0;
    while(s[len] != '\0') len++;
	for (int i = 0; i < len; ++i) 
		a[len - i - 1] = s[i] - '0';
}

void sub(int a[], int b[], int c[]) {
	numclear(c);
	
	for (int i = 0; i < 200; ++i) {
	    c[i] += a[i] - b[i];
	    if (c[i] < 0) {
	        c[i + 1] -= 1;
	        c[i] += 10;
	    }
	}
}

int main(){
    numread(num1);
    numread(num2);

    int i = 200;
    while(i > 0 && num1[i] == num2[i]) i--;
    if(num1[i] >= num2[i]) sub(num1, num2, num3);
    else{
        printf("-");
        sub(num2, num1, num3);
    }
    i = 200;
    while(i > 0 && num3[i] == 0) i--;
    for(; i >= 0; i--){
        printf("%d", num3[i]);
    }
    return 0;
}