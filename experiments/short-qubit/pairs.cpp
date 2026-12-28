// Direct, finite changes to a one-qubit circuit. No differentiation or fitting
// of a surrogate. All cumulative products are assembled in forward order.
#include <algorithm>
#include <cmath>
#include <vector>
using F=float;
struct V{F x,y,z;};
struct Angle{
    F c,s;
    Angle(float theta,bool is_y) : c(std::cos(theta)),s((is_y?-1:1)*std::sin(theta)){}
};
// Rotate around the phase-shifted axis then undo the unshifted rotation.
// On Y steps the caller swaps x/y, and the local basis has opposite handedness.
static inline V block(F x,F y,F z,F a,F b,Angle g){
    F p=a*y-b*x;
    F delta=(g.c-1)*p-g.s*z;
    F m=y+a*delta,l=g.c*z+g.s*p;
    return {x-b*delta,g.c*m+g.s*l,g.c*l-g.s*m};
}
static inline F loss(F z,F factor,F offset){
    return std::log(1.f+std::exp(factor*z+offset));
}
// Full rotation, accumulated as unit quaternions. The last row gives Z
// on input |0> and can also answer what-if queries at any cut in the circuit.
static void compose(int n,int d,const int *ids,const F *co,const F *sn,const F *w,F *r){
    std::vector<F> temp(n,1.f);
    F* __restrict__ a=temp.data();
    F* __restrict__ x=r; F* __restrict__ y=x+n;F* __restrict__ z=y+n;
    std::fill_n(x,3*n,0.f);
    for(int k=0;k<d;k++){
        F s=std::sin(w[k]*.5f),c=std::cos(w[k]*.5f),h=s*s,g=c*s;
        const F * __restrict__ u=co+size_t(ids[k])*n,* __restrict__ v=sn+size_t(ids[k])*n;
        bool odd=ids[k]&1;
        #pragma omp simd
        for(int i=0;i<n;i++){
            F f=u[i]-1,b=v[i];
            F q0=1+h*f,q1=g*(odd?b:f),q2=g*(odd?f:b),q3=(odd?h:-h)*b;
            F A=a[i],X=x[i],Y=y[i],Z=z[i];
            a[i]=q0*A-q1*X-q2*Y-q3*Z;
            x[i]=q0*X+q1*A+q2*Z-q3*Y;
            y[i]=q0*Y-q1*Z+q2*A+q3*X;
            z[i]=q0*Z+q1*Y-q2*X+q3*A;
        }
    }
    #pragma omp simd
    for(int i=0;i<n;i++){
        F A=a[i],X=x[i],Y=y[i],Z=z[i];
        F norm=1.f/(A*A+X*X+Y*Y+Z*Z);
        x[i]=2*norm*(X*Z-A*Y);
        y[i]=2*norm*(Y*Z+A*X);
        z[i]=1-2*norm*(X*X+Y*Y);
    }
}
extern "C" void batchZ(int n,int d,int count,const int *ids,const F *co,const F *sn,const F *w,F *out){
    for(int j=0;j<count;j++)
        compose(n,d,ids+j*d,co,sn,w+j*d,out+3*j*n);
}
// If R=U_d...U_1, the initial r is R^T ez. Advancing r by the OLD
// block at a position cancels that term. The unused suffix is unchanged.
// The current prefix state p follows the ACCEPTED blocks instead. Dotting r
// with each possible new state computes that trial's complete output.
template<bool binary>
static int scan(int n,int d,int cls,const int *ids,const F *cosv,const F *sinv,const int *labels,
         F *w,F *rows,F beta,F step,F cap,int *events,F *improvements){
    std::vector<F> buf(5*n,0.f);
    F* __restrict__ fac=buf.data();F* __restrict__ offset=fac+n;
    F* __restrict__ p=offset+n;
    std::fill_n(p+2*n,n,1.f);
    F *r=rows+(3*cls)*n;
    for(int j=0;j<10;j++){
        if(j==cls) continue;
        const F *q=rows+(3*j+2)*n;
        #pragma omp simd
        for(int i=0;i<n;i++) offset[i]+=std::exp(-beta*q[i]);
    }
    for(int i=0;i<n;i++){
        F t=(labels[i]==cls)?1.f:-1.f;
        fac[i]=t*beta;offset[i]=t*std::log(offset[i]);
    }
    int changes=0;
    for(int k=0;k<d;k++){
        const F* __restrict__ co=cosv+size_t(ids[k])*n;
        const F* __restrict__ sn=sinv+size_t(ids[k])*n;
        bool odd=ids[k]&1;
        F * __restrict__ x=p+(odd?n:0), * __restrict__ y=p+(odd?0:n), * __restrict__ z=p+2*n;
        F * __restrict__ X=r+(odd?n:0), * __restrict__ Y=r+(odd?0:n), * __restrict__ Z=r+2*n;
        F orig=w[k];
        F pos=binary?-orig:std::min(cap,orig+step), neg=std::max(-cap,orig-step);
        Angle old(orig,odd),alt(pos,odd),other(neg,odd);
        F diff1=0,diff2=0;
        #pragma omp simd reduction(+:diff1,diff2)
        for(int i=0;i<n;i++){
            F a=co[i],b=sn[i],u=x[i],v=y[i],f=z[i];
            F current=X[i]*u+Y[i]*v+Z[i]*f;
            V t=block(X[i],Y[i],Z[i],a,b,old);
            X[i]=t.x;Y[i]=t.y;Z[i]=t.z;
            V A=block(u,v,f,a,b,alt);
            F test=t.x*A.x+t.y*A.y+t.z*A.z;
            F base=loss(current,fac[i],offset[i]);
            diff1+=loss(test,fac[i],offset[i])-base;
            if(!binary){
                V B=block(u,v,f,a,b,other);
                diff2+=loss(t.x*B.x+t.y*B.y+t.z*B.z,fac[i],offset[i])-base;
            }
        }
        F best=std::min(0.f,diff1);
        if(!binary)best=std::min(best,diff2);
        if(best<-0.0003f){
            w[k]=(binary||diff1<=diff2)?pos:neg;
            if(w[k]!=orig){
                improvements[k]=-best;
                events[k]=(w[k]>orig)?1:-1;
                ++changes;
            }
        }
        Angle next(w[k],odd);
        #pragma omp simd
        for(int i=0;i<n;i++){
            V t=block(x[i],y[i],z[i],co[i],sn[i],next);
            x[i]=t.x;y[i]=t.y;z[i]=t.z;
        }
    }
    std::copy_n(p+2*n,n,r+2*n);
    return changes;
}
extern "C" void sweep(int n,int d,const int *ids,const F *co,const F *sn,const int *labels,
              const int *order, F *w,F *rows,F beta,F step,F cap,int *events,F *gains){
    for(int k=0;k<10;k++){
        int cls=order[k];
        auto fn=step==0?scan<true>:scan<false>;
        fn(n,d,cls,ids+cls*d,co,sn,labels,w+cls*d,rows,beta,step,cap,events+cls*d,gains+cls*d);
    }
}
