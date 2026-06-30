#include <stdio.h>

int next_permutation(int j[], int n) {
    int l, r;
    for ( l = n - 1; l > 0 && j[l] > j[l + 1]; l-- );
    if ( l == 0 )
        return 0;
    for ( r = n; j[r] < j[l]; r-- );
    int tmp = j[l];
    j[l] = j[r];
    j[r] = tmp;
    for ( l++, r = n; l < r; l++, r-- ) {
        tmp = j[l];
        j[l] = j[r];
        j[r] = tmp;
    }
    return 1;
}

int main() {
    int n;
    int arr[100];
    scanf("%d", &n);
    for(int i = 1; i <= n; i++) arr[i] = i;
    do{
        for(int i = 1; i <= n; i++){
            printf("%d ", arr[i]);
        }
        printf("\n");
    }while(next_permutation(arr, n));
    return 0;
}
