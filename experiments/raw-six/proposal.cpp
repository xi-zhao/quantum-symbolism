// Training-only proposals for echo angles. The small-angle phase model
// supplies trial points. Validation and test run the full noncommuting circuit.
#include <cmath>
#include <vector>
#include <algorithm>
extern "C" int proposals(int n, int d, const float* matrix,const int* labels,
                         const int* order, float* params,float* logits, float step){
    std::vector<float> o(n), y(n);
    int accepted=0;
    for(int l=0;l<10;l++){
        int k=order[l];
        float* v=logits+k*n;
        std::fill(o.begin(),o.end(),0.f);
        for(int j=0;j<10;j++)if(j!=k){
            for(int i=0;i<n;i++) o[i]+=std::exp(std::clamp(logits[j*n+i],-50.f,50.f));
        }
        for(int i=0;i<n;i++){
            y[i]=(labels[i]==k?-1.f:1.f);
            o[i]=std::log(o[i]);
        }
        for(int p=0;p<d;p++){
            int j=order[p+10];
            const float* u=matrix+j*n;
            float s0=0,sp=0,sm=0;
            #pragma omp simd reduction(+:s0,sp,sm)
            for(int i=0;i<n;i++){
                float b=(v[i]-o[i])*y[i], h=step*y[i]*u[i];
                s0+=std::log(1+std::exp(std::min(b,60.f)));
                sp+=std::log(1+std::exp(std::min(b+h,60.f)));
                sm+=std::log(1+std::exp(std::min(b-h,60.f)));
            }
            if(std::min(sp,sm)+.0005f<s0){
                float change=step*(sp<sm?1:-1);
                params[k*d+j]+=change;
                for(int i=0;i<n;i++)v[i]+=change*u[i];
                accepted++;
            }
        }
    }
    return accepted;
}
