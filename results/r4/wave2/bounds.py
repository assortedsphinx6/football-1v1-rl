"""Analytical bounds on recorded straight segments; all quantities in metres/seconds."""
import numpy as np

H,A,V,R=.05,8.,4.5,.7
LOW=np.array([13.,-12.])
HIGH=np.array([24.5,12.])
START=np.array([23.5,0.])
EPS=1e-7


def swept(r,delta):
    sq=np.sum(delta*delta,axis=-1)
    q=np.divide(-np.sum(r*delta,axis=-1),sq,out=np.zeros_like(sq,dtype=float),where=sq>0)
    q=np.clip(q,0.,1.)
    return np.linalg.norm(r+q[...,None]*delta,axis=-1),q


def box_distance(a,b,lo,hi):
    """Distance between two axis-aligned boxes; a,b are the first box's corners."""
    return np.linalg.norm(np.maximum(0,np.maximum(lo-b,a-hi)),axis=-1)


def reset_travel(t):
    t=np.asarray(t)
    n=np.floor(t/H+1e-12).astype(int)
    j=np.minimum(n,int(V/(A*H)))
    return H*(A*H*j*(j+1)/2+(n-j)*V)+(t-n*H)*np.minimum((n+1)*A*H,V)


def possession(path):
    """Complete shared nonreactive possession path ending at incoming release."""
    p=np.array(path)
    j=np.arange(len(p))
    rad=reset_travel(j*H)
    target=np.clip(p,LOW,HIGH)
    toward=target-START
    ratio=np.minimum(1,rad/np.maximum(np.linalg.norm(toward,axis=1),1e-30))
    end=START+toward*ratio[:,None]
    upper=np.linalg.norm(p-end,axis=1)
    win=int(np.argmin(upper))
    # Lower bound throughout each 1/16-step subinterval, including both ends.
    weights=np.arange(17)/16
    segments=p[:-1,None,:]+np.diff(p,axis=0)[:,None,:]*weights[None,:,None]
    a,b=segments[:,:-1],segments[:,1:]
    dist,_=swept(a-START,b-a)
    bound=np.maximum(dist-reset_travel((j[:-1,None]+weights[None,1:])*H),
                     box_distance(np.minimum(a,b),np.maximum(a,b),LOW,HIGH))
    return float(np.min(bound)),float(upper[win]),win,end[win].tolist()


def outgoing_velocity(position,displacement,dt):
    """A full recorded interval; a fractional terminal has no next decision."""
    v=displacement/dt
    return np.where(((position<=LOW)&(v<0))|((position>=HIGH)&(v>0)),0.,v)


def flight(k,v,b,u):
    T=(25-b[0])/u[0]
    target=b+T*u
    if not (u[0]>0 and T>0 and abs(target[1])<3.66-EPS):
        raise ValueError("uncertified field-crossing horizon")
    n=int(np.ceil(T/H))
    j=np.arange(1,n+1)[:,None]
    end_times=np.minimum(j[:,0]*H,T)
    starts=(j[:,0]-1)*H
    frac=(end_times-starts)/H
    ball=b+starts[:,None]*u
    ball_end=b+end_times[:,None]*u
    # Per-axis momentum bound. When either wall might be hit, outward velocity
    # may be removed at once. Allow an immediate reset of any opposing component.
    safe=np.minimum(k-LOW,HIGH-k)>V*(T+H)+EPS
    vlo=np.maximum(-V,np.where(safe,v,np.minimum(v,0.))-A*j*H)
    vhi=np.minimum(V,np.where(safe,v,np.maximum(v,0.))+A*j*H)
    def grid(vel):
        return np.vstack([k,k+np.cumsum(H*vel,axis=0)])
    l,h=grid(vlo),grid(vhi)
    # Subdivide to avoid combining a ball position with a much later keeper position.
    q=frac[:,None]*np.arange(9)/8
    lb=l[:-1,None,:]+H*vlo[:,None,:]*q[:,:,None]
    ub=h[:-1,None,:]+H*vhi[:,None,:]*q[:,:,None]
    bp=ball[:,None,:]+H*u*q[:,:,None]
    lower=float(np.min(box_distance(np.minimum(bp[:,:-1],bp[:,1:]),np.maximum(bp[:,:-1],bp[:,1:]),
                  np.maximum(LOW,np.minimum(lb[:,:-1],lb[:,1:])),
                  np.minimum(HIGH,np.maximum(ub[:,:-1],ub[:,1:])))))
    static=float(swept(b-k,T*u)[0])
    # Constant desired velocities, closed form until first wall reaction.
    # Test only strict pre-crossing points, including initial overlap.
    best=float(np.linalg.norm(b-k)); witness=(0.,0.,0.)
    controls=[np.zeros(2)]
    for f in (.25,.5,.75,1.):
        direction=b+f*T*u-k
        norm=np.linalg.norm(direction)
        if norm>0:
            controls.append(V*direction/norm)
    for w in controls:
        delta=w-v
        speeds=v+np.minimum(1.,j*A*H/max(np.linalg.norm(delta),1e-30))*delta
        points=grid(speeds)
        wall=np.any(((points[1:]<=LOW)&(speeds<0))|((points[1:]>=HIGH)&(speeds>0)),axis=1)
        count=int(np.flatnonzero(wall)[0])+1 if wall.any() else n
        a=points[:count]
        displacement=np.clip(points[1:count+1],LOW,HIGH)-a
        f=np.clip((T-EPS-starts[:count])/H,0,1)
        dist,fraction=swept(ball[:count]-a,(H*u-displacement)*f[:,None])
        i=int(np.argmin(dist))
        t=starts[i]+fraction[i]*f[i]*H
        if t<T-EPS/2 and dist[i]<best:
            best=float(dist[i]); witness=(float(w[0]/V),float(w[1]/V),float(t))
    return lower,best,static,float(T),witness


def status(lower,upper):
    if lower>R+EPS:
        if upper<R-EPS:
            raise ValueError("inconsistent inner/outer bounds")
        return "impossible"
    return "feasible" if upper<R-EPS else "unresolved"
