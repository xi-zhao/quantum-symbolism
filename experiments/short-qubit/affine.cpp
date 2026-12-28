// Single-qubit Bloch simulation. Only compare complete circuit losses.
// Every gate reads one raw pixel. p = accepted prefix, r = remaining measurement axis.
#include <cmath>
#include <algorithm>
#include <vector>
using F=float;
static inline void trig(F a,F &s,F &c){
    // Range [-1.5,1.5]. Next omitted terms < 4e-9.
    F q=a*a;
    s=a+a*q*(-1.f/6+q*(1.f/120+q*(-1.f/5040+q*(1.f/362880+q*(-1.f/39916800+q/6227020800.f)))));
    c=1.f+q*(-.5f+q*(1.f/24+q*(-1.f/720+q*(1.f/40320+q*(-1.f/3628800+q/479001600.f)))));
}
static inline void apply(int n,int ax,F w,F bias,const F* __restrict__ x,F* a){
    F* __restrict__ u=a+((ax+1)%3)*n;
    F* __restrict__ v=a+((ax+2)%3)*n;
    #pragma omp simd
    for(int i=0;i<n;i++){
        F c,s;trig(w*x[i]+bias,s,c);
        F U=u[i],V=v[i];
        u[i]=c*U-s*V;v[i]=s*U+c*V;
    }
}
static void init(int n,F* p){
    std::fill_n(p,2*n,0.f);
    std::fill_n(p+2*n,n,1.f);
}
// To obtain Z of the full circuit, propagate the measurement axis through the
// inverse rotations, from output to input. No derivative information is used.
extern "C" void read_z(int n,int d,const F* x,const int* pix,const int* ax,const F* w,const F* b,F* rows){
    for(int j=0;j<10;j++){
        F* r=rows+j*3*n;
        init(n,r);
        for(int k=(j+1)*d-1;k>=j*d;k--)apply(n,ax[k],-w[k],-b[k],x+n*pix[k],r);
    }
}
static inline F soft(F u){return std::log(1.f+std::exp(u));}
// Given r and p, the proposed score is r dot R_ax(w*x) p.
static F score(int n,const F* __restrict__ x,int ax,F w,F bias,const F* extra,const F* r,const F* p,const F* fac,const F* off){
    const int k=n*ax,u=n*((ax+1)%3),v=n*((ax+2)%3);
    F sum=0;
    #pragma omp simd reduction(+:sum)
    for(int i=0;i<n;i++){
        F s,c;trig(w*x[i]+bias,s,c);
        F z=r[k+i]*p[k+i]+c*(r[u+i]*p[u+i]+r[v+i]*p[v+i])+s*(p[u+i]*r[v+i]-p[v+i]*r[u+i]);
        sum+=soft(fac[i]*z+off[i])+extra[i]*z;
    }
    return sum;
}
extern "C" void search(int n,int d,const F* x,const int* y,const int* order,
   int* pix,int* ax,F* w,F* b,F* rows,F beta,F step,F cap,
   int mode,const int* iprop,const int* aprop,F* cost,const F* delta,F bs){
    std::vector<F> buf(5*n);
    F* fac=buf.data(),*off=fac+n,*p=off+n;
    for(int h=0;h<10;h++){
        int j=order[h];
        const F* extra=delta+j*n;
        F* r=rows+3*n*j;
        init(n,p);
        std::fill_n(off,n,0.f);
        for(int a=0;a<10;a++)if(a!=j){
            const F* z=rows+(3*a+2)*n;
            #pragma omp simd
            for(int i=0;i<n;i++)off[i]+=std::exp(-beta*z[i]);
        }
        #pragma omp simd
        for(int i=0;i<n;i++){
            F sign=y[i]==j?1.f:-1.f;
            fac[i]=sign*beta;
            off[i]=sign*std::log(off[i]);
        }
        for(int k=j*d;k<(j+1)*d;k++){
            int orig=ax[k],id=pix[k];
            F a=w[k];
            const F* img=x+n*id;
            apply(n,orig,a,b[k],img,r);
            F best=score(n,img,orig,a,b[k],extra,r,p,fac,off);
            auto trial=[&](int idx,int axis,F z){
                F val=score(n,x+idx*n,axis,z,b[k],extra,r,p,fac,off);
                if(val<best-0.00012f){best=val;pix[k]=idx;ax[k]=axis;w[k]=z;}
            };
            if(step>0){
                trial(id,orig,std::min(a+step,cap));
                trial(id,orig,std::max(a-step,-cap));
            }
            if(mode&1){
                int t=iprop[k],b=aprop[k];
                if(t!=id||b!=orig){
                    trial(t,b,w[k]);
                    if(mode&4){
                        trial(t,b,std::min(a+step,cap));
                        trial(t,b,std::max(a-step,-cap));
                    }
                }
            }
            if(bs>0){
                F base=b[k];
                for(F v:{std::min(.24f,base+bs),std::max(-.24f,base-bs)}){
                    F val=score(n,x+pix[k]*n,ax[k],w[k],v,extra,r,p,fac,off);
                    if(val<best-0.00012f){best=val;b[k]=v;}
                }
            }
            if(mode&2){
                F z=0;
                #pragma omp simd reduction(+:z)
                for(int i=0;i<n;i++){
                    F dot=p[i]*r[i]+p[i+n]*r[i+n]+p[i+2*n]*r[i+2*n];
                    z+=soft(fac[i]*dot+off[i])+extra[i]*dot;
                }
                cost[k]=(z-best)/n;
            }
            apply(n,ax[k],w[k],b[k],x+n*pix[k],p);
        }
        std::copy_n(p+2*n,n,r+2*n);
    }
}
