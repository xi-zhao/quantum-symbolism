// Parameter gradient for one 1-qubit circuit made of local pairs.
// Each Rz(x_i), Rz(-x_j) pair is combined by trigonometric addition.
// A pair conjugates Rx(w) or Ry(w), then its inverse rotation about X or Y
// cancels the response to a uniform input. No intermediate measurement.
#include <cmath>
#include <algorithm>
#include <vector>
extern "C" void pair_step(int n,int d,int classes, int dual,
    const float *ct, const float *st,const float *w, float *states,
    const float *gradZ, float *grad, int reverse) {
    #pragma omp parallel for schedule(static)
    for(int j=0;j<classes;j++){
        float *out=states+3*j*n;
        std::vector<float> scratch(reverse?3*n:0);
        float *v=reverse?scratch.data():out;
        if(reverse) {
            for(int h=0;h<n;h++) {
                v[h]=out[n+h]*gradZ[j*n+h];
                v[n+h]=-out[h]*gradZ[j*n+h];
            }
        }else{
            std::fill_n(v,2*n,0.f);std::fill_n(v+2*n,n,1.f);
        }
        for(int kk=0;kk<d;kk++){
            int k=reverse?d-1-kk:kk;
            float c=std::cos(w[j*d+k]),s=std::sin(w[j*d+k]);
            const float * __restrict__ u=ct+k*n;
            const float * __restrict__ r=st+k*n;
            float * __restrict__ x=v;
            float * __restrict__ y=v+n;
            float * __restrict__ z=v+2*n;
            // When toggled, rotate coordinates by 90 degrees at odd positions.
            bool onY=dual && (k&1);
            if(onY)std::swap(x,y);
            float ss=onY?-s:s;
            if(!reverse){
                #pragma omp simd
                for(int h=0;h<n;h++){
                    float X=x[h],Y=y[h],Z=z[h];
                    float p=u[h]*Y-r[h]*X;
                    float dp=(c-1)*p-ss*Z;
                    float m=Y+u[h]*dp;
                    float l=c*Z+ss*p;
                    x[h]=X-r[h]*dp;
                    y[h]=c*m+ss*l;
                    z[h]=c*l-ss*m;
                }
            }else{
                float g=0.f;
                #pragma omp simd reduction(+:g)
                for(int h=0;h<n;h++){
                    float X=x[h],Y=y[h],Z=z[h];
                    float m=c*Y-ss*Z;
                    float l=c*Z+ss*Y;
                    g+=((u[h]-1)*X+r[h]*m);
                    float p=u[h]*m-r[h]*X;
                    float dp=(c-1)*p+ss*l;
                    x[h]=X-r[h]*dp;
                    y[h]=m+u[h]*dp;
                    z[h]=c*l-ss*p;
                }
                grad[j*d+k]=g;
            }
        }
    }
}
