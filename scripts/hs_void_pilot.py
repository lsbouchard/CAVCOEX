"""Empty-ball (void) probability p(R) for hard spheres: NVT Monte Carlo, uniform probes.
usage: python hs_void.py <mode> <seed> <n_samples> <probes_per_sample>
mode = fluid | solid | vacancy    (N=256, 256, 255; periodic cube; sigma=1)
Densities: Fernandez et al. PRL 108, 165701 (2012) coexistence, v_f=1.06448, v_s=0.96405."""
import sys, numpy as np, numba as nb, json, time
RHO_F=1/1.06448; RHO_S=1/0.96405
RMIN,RMAX,NB=0.45,1.05,240   # histogram of nearest-centre distance

@nb.njit(cache=True)
def overlap(x,i,xi,L):
    for j in range(x.shape[0]):
        if j==i: continue
        d0=x[j,0]-xi[0]; d0-=L*np.round(d0/L)
        d1=x[j,1]-xi[1]; d1-=L*np.round(d1/L)
        d2=x[j,2]-xi[2]; d2-=L*np.round(d2/L)
        if d0*d0+d1*d1+d2*d2<1.0: return True
    return False

@nb.njit(cache=True)
def sweeps(x,L,dmax,ns):
    N=x.shape[0]; acc=0; xi=np.empty(3)
    for s in range(ns):
        for k in range(N):
            i=np.random.randint(N)
            for c in range(3):
                xi[c]=x[i,c]+dmax*(2*np.random.random()-1)
            if not overlap(x,i,xi,L):
                for c in range(3): x[i,c]=xi[c]-L*np.floor(xi[c]/L)
                acc+=1
    return acc/(ns*N)

@nb.njit(cache=True)
def any_overlap(x,L):
    N=x.shape[0]
    for i in range(N):
        for j in range(i+1,N):
            d0=x[j,0]-x[i,0]; d0-=L*np.round(d0/L)
            d1=x[j,1]-x[i,1]; d1-=L*np.round(d1/L)
            d2=x[j,2]-x[i,2]; d2-=L*np.round(d2/L)
            if d0*d0+d1*d1+d2*d2<1.0: return True
    return False

@nb.njit(cache=True)
def probe(x,L,nc,nprobe,hist):
    N=x.shape[0]; w=L/nc
    head=-np.ones(nc*nc*nc,np.int64); nxt=-np.ones(N,np.int64)
    for i in range(N):
        c=(int(x[i,0]/w)%nc)*nc*nc+(int(x[i,1]/w)%nc)*nc+(int(x[i,2]/w)%nc)
        nxt[i]=head[c]; head[c]=i
    db=(RMAX-RMIN)/NB
    for p in range(nprobe):
        u0=L*np.random.random(); u1=L*np.random.random(); u2=L*np.random.random()
        c0=int(u0/w)%nc; c1=int(u1/w)%nc; c2=int(u2/w)%nc
        m=1e9
        for a in range(-1,2):
            for b in range(-1,2):
                for c in range(-1,2):
                    cc=((c0+a)%nc)*nc*nc+((c1+b)%nc)*nc+((c2+c)%nc)
                    j=head[cc]
                    while j>=0:
                        d0=x[j,0]-u0; d0-=L*np.round(d0/L)
                        d1=x[j,1]-u1; d1-=L*np.round(d1/L)
                        d2=x[j,2]-u2; d2-=L*np.round(d2/L)
                        r2=d0*d0+d1*d1+d2*d2
                        if r2<m: m=r2
                        j=nxt[j]
        d=np.sqrt(m)
        if d>=RMAX: hist[NB]+=1
        elif d>=RMIN: hist[int((d-RMIN)/db)]+=1

@nb.njit(cache=True)
def gcontact(x,L,dr):
    N=x.shape[0]; n=0
    for i in range(N):
        for j in range(i+1,N):
            d0=x[j,0]-x[i,0]; d0-=L*np.round(d0/L)
            d1=x[j,1]-x[i,1]; d1-=L*np.round(d1/L)
            d2=x[j,2]-x[i,2]; d2-=L*np.round(d2/L)
            if d0*d0+d1*d1+d2*d2<(1+dr)**2: n+=1
    return n

def fcc(ncell,L):
    a=L/ncell; b=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    return np.array([(np.array([i,j,k])+bb)*a for i in range(ncell) for j in range(ncell) for k in range(ncell) for bb in b])+0.01

def main():
    mode=sys.argv[1]; seed=int(sys.argv[2]); nsamp=int(sys.argv[3]); npr=int(sys.argv[4])
    np.random.seed(seed)
    @nb.njit
    def setseed(s): np.random.seed(s)
    setseed(seed)
    if mode=='fluid':
        N=256; rho=RHO_F; L=(N/rho)**(1/3)
        L0=(N/0.70)**(1/3); x=fcc(4,L0); sweeps(x,L0,0.3,3000)       # melt at low density
        Lc=L0
        while Lc>L:                                                   # compress
            Ln=max(L,Lc*0.999); xn=x*(Ln/Lc)
            if not any_overlap(xn,Ln): x=xn; Lc=Ln
            sweeps(x,Lc,0.08,5)
        dmax=0.08
    else:
        N=256; rho=RHO_S; L=(N/rho)**(1/3); x=fcc(4,L); dmax=0.06
        if mode=='vacancy': x=np.delete(x,137,axis=0); N=255
    assert not any_overlap(x,L)
    acc=sweeps(x,L,dmax,20000)
    nc=int(L/1.05); nblk=20; H=np.zeros((nblk,NB+1)); t=time.time(); gc=0; ng=0
    for b in range(nblk):
        h=np.zeros(NB+1,np.int64)
        for s in range(nsamp//nblk):
            sweeps(x,L,dmax,10); probe(x,L,nc,npr,h)
            gc+=gcontact(x,L,0.01); ng+=1
        H[b]=h
        print(mode,'block',b,'elapsed',round(time.time()-t),flush=True)
    tot=(nsamp//nblk)*npr
    # survival: fraction with nearest distance > edge_k
    surv=(H[:,::-1].cumsum(axis=1)[:,::-1])/tot       # surv[k] = P(d>=RMIN+k*db)
    edges=RMIN+np.arange(NB+1)*(RMAX-RMIN)/NB
    rhoN=N/L**3
    # contact value from pair count in shell [1,1.01] (crude, first-order corrected not applied)
    shell=4*np.pi/3*((1.01)**3-1); g_est=gc/ng/(N/2*rhoN*shell)
    np.savez(f'void_{mode}_{seed}.npz',edges=edges,mean=surv.mean(0),se=surv.std(0,ddof=1)/np.sqrt(nblk),
             blocks=surv,N=N,L=L,rho=rhoN,acc=acc,g_shell=g_est,probes=tot)
    print(mode,'N',N,'L',L,'rho',rhoN,'acc',acc,'g(1..1.01) avg',g_est,'probes',tot)
    for R in (0.5,0.6,0.7,0.8,0.9,1.0):
        k=int(round((R-RMIN)/((RMAX-RMIN)/NB))); print(R,surv.mean(0)[k],surv.std(0,ddof=1)[k]/np.sqrt(nblk))
main()
