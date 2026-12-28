// Bloch-vector simulator for batches of independent 1-qubit circuits.
// Compile with g++ -O3 -ffast-math -fopenmp -march=native -fPIC -shared.
// No post-processing layers. adjoint() needs only final Bloch vectors.
#include <algorithm>
#include <vector>

// Single precision training kernel. Abs angle <= 1 by construction.
// Truncation errors before float rounding are < 2.1e-9 and 1.7e-10.
static inline void trig(float a,float &s,float &c) {
    float q=a*a;
    s=a+a*q*(-1.f/6+q*(1.f/120+q*(-1.f/5040+q*(1.f/362880-q/39916800))));
    c=1.f+q*(-.5f+q*(1.f/24+q*(-1.f/720+q*(1.f/40320-q/3628800))));
}
extern "C" void forward(int n,int d,int classes,const int *pix,const int *axis,
    const float *pixels, const float *w,float *states) {
    #pragma omp parallel for schedule(static)
    for(int j=0; j<classes; ++j) {
        float *v=states+3*n*j;
        std::fill_n(v,2*n,0.f);std::fill_n(v+2*n,n,1.f);
        for(int k=0;k<d;k++){
            const float * __restrict__ f=pixels+pix[k]*n;
            float * __restrict__ x=v+((axis[k]+1)%3)*n;
            float * __restrict__ y=v+((axis[k]+2)%3)*n;
            const float coef=w[j*d+k];
            #pragma omp simd
            for(int h=0;h<n;h++){
                float a=coef*f[h],s,c;
                trig(a,s,c);
                float u=x[h],r=y[h];
                x[h]=c*u-s*r;y[h]=s*u+c*r;
            }
        }
    }
}
extern "C" void adjoint(int n,int d,int classes,const int *pix,const int *axis,
    const float *pixels,const float *w,const float *states,const float *gradZ,float *grad) {
    #pragma omp parallel for schedule(static)
    for(int j=0; j<classes; ++j) {
        // v cross dL/dv transforms by the same inverse rotation as v.
        const float *t=states+3*n*j;
        std::vector<float> storage(3*n);
        float *v=storage.data();
        for(int h=0;h<n;h++){
            v[h]=t[n+h]*gradZ[j*n+h];
            v[h+n]=-t[h]*gradZ[j*n+h];
        }
        for(int k=d-1;k>=0;k--){
            const float * __restrict__ f=pixels+pix[k]*n;
            const float * __restrict__ z=v+axis[k]*n;
            float * __restrict__ x=v+((axis[k]+1)%3)*n;
            float * __restrict__ y=v+((axis[k]+2)%3)*n;
            const float coef=w[j*d+k];
            float g=0;
            #pragma omp simd reduction(+:g)
            for(int h=0;h<n;h++){
                float a=coef*f[h],s,c;
                trig(a,s,c);
                g+=f[h]*z[h];
                float u=x[h],r=y[h];
                x[h]=c*u+s*r;y[h]=c*r-s*u;
            }
            grad[j*d+k]=g;
        }
    }
}
