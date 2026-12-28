// CPU simulator for the sample-driven pulse gates. All three coordinates
// are kept until the echo blocks are composed. No measurement between samples.
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#ifdef PULSE_DOUBLE
using Real = double;
#else
using Real = float;
#endif

// x[t] is a raw signed 16-bit sample. Simulate U^dagger Z U on the Bloch sphere.
// For each t the chronological order in U is Rx(g*x[t]), Rz(phi).
extern "C" void pulses(int n, int length, int bands, int gains, const int16_t* pcm,
                      const Real* phi, const Real* scale, Real* out) {
    const int D=bands*gains;
    std::vector<Real> C(bands),S(bands);
    for(int j=0;j<bands;j++){C[j]=std::cos(phi[j]); S[j]=std::sin(phi[j]);}
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        for(int g=0;g<gains;g++){
            Real *x=out+size_t(i)*3*D+g*bands, *y=x+D, *z=y+D;
            std::fill(x,x+bands,0.f);
            std::fill(y,y+bands,0.f);
            std::fill(z,z+bands,1.f);
            for(int t=length-1;t>=0;t--){
                Real a=scale[g]*pcm[i*length+t]/32768.f;
                Real c=std::cos(a),s=std::sin(a);
                #pragma omp simd
                for(int j=0;j<bands;j++){
                    Real u=C[j]*x[j]+S[j]*y[j], v=C[j]*y[j]-S[j]*x[j];
                    x[j]=u;
                    y[j]=c*v+s*z[j];
                    z[j]=c*z[j]-s*v;
                }
            }
            for(int j=0;j<bands;j++){
                Real l=1/std::sqrt(x[j]*x[j]+y[j]*y[j]+z[j]*z[j]);
                x[j]*=l; y[j]*=l; z[j]*=l;
            }
        }
    }
}

// Symmetric echo: Rz(-a), F(a/2), Z F(a) Z, F(a/2), Rz(-a).
// F(a) = U^dagger Rz(a) U. Fuse neighboring unitaries as unit quaternions.
// For each class the qubit is prepared on +X. The final Rx(pi/2) reads Y.
extern "C" void echoes(int n, int frames, int bands, int groups, int classes,
                       const Real* pulses, const double* angles, double* scores) {
    int D=frames*bands;
    std::vector<double> cs(classes*groups*bands*4);
    for(int j=0;j<classes*groups*bands;j++){
        double a=angles[j];
        cs[4*j]=std::cos(a*.5); cs[4*j+1]=std::sin(a*.5);
        cs[4*j+2]=std::cos(a); cs[4*j+3]=std::sin(a);
    }
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        for(int k=0;k<classes;k++){
            double X=1,Y=0,Z=0;
            for(int t=0;t<frames;t++){
                const Real* u=pulses+(size_t(i)*D+t*bands)*3;
                const double* a=cs.data()+((k*groups+t*groups/frames)*bands)*4;
                for(int j=0;j<bands;j++,a+=4){
                    double z=u[2*bands+j],c=a[0],s=a[1];
                    double r=1-2*s*s*z*z, f=-2*s*(1-c)*z*z;
                    double h=2*s*z*(1-(1-c)*z*z);
                    double q=r*a[2]+h*a[3], w=h*a[2]-r*a[3];
                    double x=f*u[j],y=f*u[bands+j];
                    double l=y*Z-w*Y,m=w*X-x*Z,p=x*Y-y*X;
                    X+=2*(q*l+y*p-w*m);
                    Y+=2*(q*m+w*l-x*p);
                    Z+=2*(q*p+x*m-y*l);
                }
            }
            scores[i*classes+k]=.5-.5*Y;
        }
    }
}
