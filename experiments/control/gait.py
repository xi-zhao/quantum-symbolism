from dog import *
from multiprocessing import Pool
if __name__=='__main__':
    model()
    mu=init.copy();mu[2]=-.98
    rg=np.random.default_rng(249)
    scale=np.array([.39,.085,.38,.095,.065,.105,.06,.039,.037,.38,11,.46])
    L=np.array([1.9,.12,-2.2,.10,.65,-2,-.18,-.08,-.16,.05,50,1.5])
    U=np.array([4.3,.56,.1,.52,1.04,-1.42,.18,.15,.16,1.65,115,4])
    records=[]
    with Pool(3) as pool:
        for i in range(16):
            P=(mu+rg.normal(size=(24,12))*scale*.94**i).clip(L,U)
            s=pool.map(score,P)
            top=np.argsort(s)[::-1][:6];mu=P[top].mean(0)
            print(i,max(s),mu.round(3),flush=True)
            records.extend([mu,P[top[0]]])
        def utility(p):
            a=run(p,6)
            return a[-1,0]-abs(a[-1,1])*2+len(a)*.005-abs(a[:,6]).max()*2
        best=max(records,key=utility)
        np.save('gait.npy',best)
        print('best',best,'x y z',run(best,8)[-1,:3])
