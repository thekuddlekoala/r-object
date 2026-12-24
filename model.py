import numpy as np
from PIL import Image
g=lambda p:np.asarray(Image.open(p)).astype(float)
def down(a,wx,wy):
    H,W=a.shape[0]//4*4,a.shape[1]//4*4; a=a[:H,:W]
    b=sum(w*a[:,j::4] for j,w in enumerate(wx)); return sum(w*b[j::4] for j,w in enumerate(wy))
def gau(a,s,r,ax):
    k=np.exp(-np.arange(-r,r+1)**2/(2*s*s)); k/=k.sum(); p=[(0,0)]*3; p[ax]=(r,r); b=np.pad(a,p,'edge'); n=a.shape[ax]
    return sum(k[i]*np.take(b,range(i,i+n),ax) for i in range(2*r+1))
def up(l,H,W):
    def ix(n,m): 
        x=(np.arange(n)+.5)/n*m-.5; i=np.floor(x).astype(int); f=x-i; return np.clip(i,0,m-1),np.clip(i+1,0,m-1),f
    a,b,f=ix(H,l.shape[0]); l=l[a]*(1-f)[:,None,None]+l[b]*f[:,None,None]
    a,b,f=ix(W,l.shape[1]); return l[:,a]*(1-f)[None,:,None]+l[:,b]*f[None,:,None]
def blur(a,size,wx=(.25,)*4,wy=(.25,)*4,reach=None,share=True,level=None):
    H,W=a.shape[:2]; s=max(size,8)*np.sqrt(H*W/(3840*2160))/4
    r=reach or next((x for x in(6,10,14) if x>=2*s),14)
    l=gau(gau(down(a,wx,wy),s,r,0),s,r,1); u=up(l,H,W); t=min(size/12,1)
    return np.sqrt((1-t)*a**2+t*u**2)
def tone(x):
    s=x*1.0098; r=s*s*(2.86323-.12587*s)/(s*(1.98625*s+2.29460)+1)
    sh=1.00999-(1.00999-.793171)*(1+.32012*np.maximum(x-2.1313,0))**-2.07968
    return np.where(x>2.1313,sh,r)
_x=np.linspace(0,9,40001)
_y=255*np.sqrt(tone(_x))
def lin(d): return np.interp(d,_y,_x)
def show(l): return np.interp(l,_x,_y)
def blurd(a,size,**k): return np.round(show(blur(np.sqrt(lin(a)),size,**k)**2))
def samp(a,pos,ax):
    n=a.shape[ax]; x=np.clip(pos-.5,0,n-1); i=np.floor(x).astype(int); j=np.minimum(i+1,n-1); f=(x-i).reshape([-1 if d==ax else 1 for d in range(3)])
    return np.take(a,i,ax)*(1-f)+np.take(a,j,ax)*f
def down2(a,ox,oy,cov=None):
    for ax,o in((0,oy),(1,ox)):
        n=a.shape[ax]; m=n//4; c=cov or n/m
        a=sum(samp(a,(np.arange(m)+t)*c,ax) for t in o)/len(o)
    return a
BOX=(.125,.375,.625,.875)
def blur2(d,size,ox=BOX,oy=None,cov=None,reach=None):
    a=np.sqrt(lin(d)); H,W=a.shape[:2]; s=max(size,8)*np.sqrt(H*W/(3840*2160))/4
    r=reach or next((x for x in(6,10,14) if x>=2*s),14)
    l=down2(a,ox,oy or ox,cov); u=up(gau(gau(l,s,r,0),s,r,1),H,W); t=min(size/12,1)
    return np.round(show((1-t)*a**2+t*u**2))
