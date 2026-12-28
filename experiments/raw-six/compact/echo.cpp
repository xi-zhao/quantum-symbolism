// Single complete pass U, Rz, U^dagger, Rz. N = U^dagger Z U is computed by
// the original raw-sample pulse simulator. This is an SO(3) product, not a
// classifier on measured intermediate features.
#include <cmath>
#include <vector>
#include <cstdint>
struct Block {
    int base;
    double c, s;
};
extern "C" void short_echo(int n, int d, int k, const double* axes,
                           const double* angles, double* prob) {
    std::vector<Block> blocks;
    std::vector<int> start(1,0);
    for(int j=0;j<k;j++){
        for(int t=0;t<100;t++){
            for(int b=0;b<d;b++){
                double a=angles[(j*10+t/10)*d+b];
                if(a!=0) blocks.push_back({t*d*3+b,std::cos(.5*a),std::sin(.5*a)});
            }
        }
        start.push_back(int(blocks.size()));
    }
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        const double* u=axes+size_t(i)*100*3*d;
        for(int j=0;j<k;j++){
            double X=1,Y=0,Z=0;
            for(int h=start[j];h<start[j+1];h++){
                const auto& block=blocks[h];
                const double* a=u+block.base;
                double s=block.s,c=block.c;
                double q=c*c+s*s*a[2*d],x=c*s*a[0]+s*s*a[d];
                double y=c*s*a[d]-s*s*a[0],z=c*s*(a[2*d]-1);
                double l=y*Z-z*Y,m=z*X-x*Z,p=x*Y-y*X;
                X+=2*(q*l+y*p-z*m);
                Y+=2*(q*m+z*l-x*p);
                Z+=2*(q*p+x*m-y*l);
            }
            prob[i*k+j]=.5-.5*Y;
        }
    }
}
