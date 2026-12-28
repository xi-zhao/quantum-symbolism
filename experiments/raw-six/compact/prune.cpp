// Finite, derivative-free trials for the weak echo proposal only.
// Test removing a pulse first. Update the class logit if it lowers penalized loss.
#include <cmath>
#include <algorithm>
#include <vector>
extern "C" int sparse(int n,int d,const float* features,const int* y,const int* order,
                      float* w,float* pred,const float* steps,float cost){
    std::vector<float> offset(n),sign(n);
    int changed = 0;
    for(int c=0;c<10;c++){
        int k=order[c];
        float *p=pred+n*k;
        std::fill(offset.begin(),offset.end(),0.f);
        for(int j=0;j<10;j++)if(j!=k){
            for(int i=0;i<n;i++)
                offset[i]+=std::exp(std::clamp(pred[n*j+i],-50.f,50.f));
        }
        for(int i=0;i<n;i++){
            offset[i]=std::log(offset[i]);
            sign[i]=y[i]==k?-1.f:1.f;
        }
        for(int l=0;l<d;l++){
            int j=order[10+l];
            float old=w[k*d+j],s=steps[j];
            float delta[5]={0,-old,s,-s,0};
            if(old!=0) delta[4]=-.5f*old;
            float best=0, update=0;
            for(int z=0;z<5;z++){
                float dv=delta[z];
                if(z && dv==0)continue;
                const float* u=features+n*j;
                float total=0;
                #pragma omp simd reduction(+:total)
                for(int i=0;i<n;i++){
                    float a=sign[i]*(p[i]+dv*u[i]-offset[i]);
                    total+=std::log(1+std::exp(std::min(a,60.f)));
                }
                total += (old + dv != 0) ? cost : 0;
                if(!z || total < best-.001f){best=total; update=dv;}
            }
            if(update!=0){
                w[k*d+j]=old+update;
                const float* u=features+n*j;
                for(int i=0;i<n;i++)p[i]+=update*u[i];
                changed++;
            }
        }
    }
    return changed;
}
