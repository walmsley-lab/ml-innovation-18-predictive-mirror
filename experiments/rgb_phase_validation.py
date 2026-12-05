import argparse
import json
import numpy as np
import jax
import jax.numpy as jnp

def data(seed,n,length=20,size=12):
    rng=np.random.default_rng(seed)
    frames=np.zeros((n,length+1,size,size,3),np.float32)
    visible=np.ones((n,length),np.float32)
    for i in range(n):
        y=int(rng.integers(2,size-2)); x=int(rng.integers(size))
        direction=int(rng.choice([-1,1]))
        color=rng.uniform(.4,1,3)
        for t in range(length+1):
            frames[i,t,y,(x+t*direction)%size]=color
        start=int(rng.integers(4,9))
        visible[i,start:start+int(rng.integers(3,7))]=0
    obs=frames[:,:-1]*visible[:,:,None,None,None]
    return jnp.asarray(obs),jnp.asarray(visible),jnp.asarray(frames[:,1:])

def predict(p,x,visible,mode,phase_offset=0.):
    b,t,h,w,c=x.shape
    flat=x.reshape(b,t,-1)
    def step(carry,u):
        state,phi=carry
        obs,vis=u
        phi=phi+.1+jax.nn.softplus(p["freq"])
        clock=jnp.broadcast_to(jnp.stack([jnp.cos(phi+phase_offset),jnp.sin(phi+phase_offset)],-1),(b,2))
        q=state@p["q"]
        cue=clock if mode=="phase" else q
        gate=jax.nn.sigmoid(jnp.concatenate([cue,vis[:,None]],-1)@p["gate"])
        candidate=jnp.tanh(obs@p["in"]+state@p["rec"])
        state=(1-gate)*state+gate*candidate
        return (state,phi),jax.nn.sigmoid(state@p["out"]+p["bias"])
    _,y=jax.lax.scan(step,(jnp.zeros((b,16)),jnp.array(0.)),(flat.swapaxes(0,1),visible.T))
    return y.swapaxes(0,1).reshape(b,t,h,w,c)

def run(seed,mode,steps):
    x,v,y=data(seed+1000,64); vx,vv,vy=data(seed+2000,32); tx,tv,ty=data(seed+3000,32)
    d=int(np.prod(x.shape[2:]))
    rng=np.random.default_rng(seed)
    p={k:jnp.asarray(rng.normal(0,.1,shape),dtype=jnp.float32) for k,shape in {"freq":(),"q":(16,2),"gate":(3,16),"in":(d,16),"rec":(16,16),"out":(16,d)}.items()}
    p["bias"]=jnp.full((d,),-3.)
    def loss(p,x,v,y):
        pred=predict(p,x,v,mode)
        return jnp.mean((1+30*(y>0))*(pred-y)**2)
    grad=jax.jit(jax.value_and_grad(loss))
    val=jax.jit(loss)
    best=p; score=float(val(p,vx,vv,vy))
    for _ in range(steps):
        _,g=grad(p,x,v,y)
        p=jax.tree_util.tree_map(lambda a,b:a-.05*b,p,g)
        s=float(val(p,vx,vv,vy))
        if s<score: best,score=p,s
    def metrics(pred):
        err=(pred-ty)**2
        missing=tv==0
        reappear=(tv[:,1:]>0)&(tv[:,:-1]==0)
        return dict(mse=float(err.mean()),occluded_mse=float(err[missing].mean()),
                    reappearance_mse=float(err[:,1:][reappear].mean()),
                    foreground_mse=float(err[ty>0].mean()))
    return dict(normal=metrics(predict(best,tx,tv,mode)),phase_shift=metrics(predict(best,tx,tv,mode,np.pi)),
                persistence=metrics(tx),stored_params=sum(a.size for a in best.values()))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--steps",type=int,default=200); a=p.parse_args()
    print(json.dumps([dict(seed=s,mode=m,**run(s,m,a.steps)) for s in (11,23,41) for m in ("phase","state")],indent=2))
