"""Train a small causal recurrent phase-gated predictor with JAX."""
import argparse
import json
import numpy as np
import jax
import jax.numpy as jnp

def data(seed,n,length=32):
    rng=np.random.default_rng(seed)
    x=np.zeros((n,length+1),np.float32)
    x[:,0]=rng.normal(size=n)
    for t in range(length):
        x[:,t+1]=.9*x[:,t]+rng.normal(0,.3,n)
    visible=rng.random((n,length))>.4
    obs=np.where(visible,x[:,:-1]+rng.normal(0,.2,(n,length)),0)
    return jnp.asarray(np.stack([obs,visible],-1),dtype=jnp.float32),jnp.asarray(x[:,1:])

def predict(p,x,mode):
    def step(c,u):
        h,phi=c
        phi=phi+.1+2*jax.nn.sigmoid(p[0])
        cue=jnp.stack([jnp.cos(phi),jnp.sin(phi)],-1) if mode=="phase" else jnp.stack([h,jnp.abs(h)],-1)
        g=jax.nn.sigmoid(p[1]+cue@p[2:4]+u@p[4:6])
        candidate=jnp.tanh(p[6]*h+u@p[7:9])
        h=(1-g)*h+g*candidate
        return (h,phi),p[9]*h+p[10]
    init=(jnp.zeros(x.shape[0]),jnp.zeros(x.shape[0]))
    return jax.lax.scan(step,init,jnp.swapaxes(x,0,1))[1].T

def run(seed,mode,steps=200):
    x,y=data(seed+1000,128)
    vx,vy=data(seed+2000,64)
    tx,ty=data(seed+3000,64)
    p=jax.random.normal(jax.random.PRNGKey(seed),(11,))*.1
    def loss(p,x,y):
        return jnp.mean((predict(p,x,mode)-y)**2)
    grad=jax.jit(jax.grad(loss))
    best=p
    best_loss=float(loss(p,vx,vy))
    for _ in range(steps):
        p=p-.05*grad(p,x,y)
        v=float(loss(p,vx,vy))
        if v<best_loss:
            best,best_loss=p,v
    pred=predict(best,tx,mode)
    missing=tx[:,:,1]==0
    return dict(mse=float(jnp.mean((pred-ty)**2)),
                occluded_mse=float(jnp.sum(jnp.where(missing,(pred-ty)**2,0))/jnp.maximum(1,missing.sum())),
                persistence_mse=float(jnp.mean((tx[:,:,0]-ty)**2)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=200)
    args=p.parse_args()
    print(json.dumps([dict(seed=s,mode=m,**run(s,m,args.steps)) for s in (11,23,41) for m in ("phase","nonphase")],indent=2))

if __name__=="__main__":
    main()
