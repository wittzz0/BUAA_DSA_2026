#include <stdio.h>
#include <stdlib.h>
typedef long long ll;

ll sum = 0;
int cnt[1000000];

int main() {

    ll x;
    scanf("%lld", &x);
    while(x != 999999) {
        if(x > 0) {
            cnt[x]++;
            sum += x;
        }else if(x < 0) {
            x = -x;
            ll tmp = 0;
            if(sum >= x) {
                int i = 1;
                while(tmp < x) {
                    while(cnt[i] == 0) i++;
                    tmp += i;
                    cnt[i]--;
                }
                sum -= x;
                if(tmp > x) cnt[tmp - x]++;
            }
        }else {
            ll tmp = 0;
            for(int i = 1; i < 10; i++) {
                tmp += cnt[i] * i;
                cnt[i] = 0;
            }
            cnt[tmp]++;
        }
        scanf("%lld", &x);
    }
    
    for(int i = 1; i < 1000000; i++) {
        for(int j = 0; j < cnt[i]; j++) {
            printf("%d ", i);
        }
    }
    return 0;
}