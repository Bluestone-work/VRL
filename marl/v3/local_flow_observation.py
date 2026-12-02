"""Single-cluster flow channels in the same moving frame as the twelve actions."""
import numpy as np

MODES=('none','oracle_speed','oracle_vector','tracer','drift')
WIDTH=4
SCALE_MM_S=.1


def in_action_frame(vector,delta,normal):
    length=np.linalg.norm(delta)
    tangent=delta/length if length>1.e-8 else np.array([1.,0.,0.])
    return np.stack([tangent,normal,np.cross(tangent,normal)])@vector


def tracer_velocity(old,current,centre,elapsed):
    if not len(old) or not len(current):
        return np.zeros(3),0.
    delta=current[:,None,:]-old[None,:,:]
    dist=np.linalg.norm(delta,axis=-1)
    nearest=dist.argmin(1)
    mutual=dist.argmin(0)[nearest]==np.arange(len(current))
    away=np.linalg.norm(current-centre,axis=1)
    keep=mutual & (dist[np.arange(len(current)),nearest] < min(.75,.08+1.6*elapsed)) & (away<=1.5)
    if not keep.any():
        return np.zeros(3),0.
    v=np.median(delta[np.arange(len(current)),nearest][keep]/elapsed,axis=0)
    confidence=min(1.,.5*keep.sum())/(1.+float(np.min(away[keep])))
    return v,confidence


class LocalFlow:
    def __init__(self,mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode=mode
        self.previous=None
        self.cached=(np.zeros(3),0.)
        self.n=self.valid=self.angled=0
        self.err2=self.cosine=self.truth_energy=0.

    def camera(self,est,i,stamp,sent,speed,dt):
        # Use positions from two delivered exposures and commands between those exposures.
        if self.previous is not None and self.previous[0]==stamp:
            return self.cached
        pos=est.pos[i]
        seen=bool(est.measured_axes[i].all())
        particles=np.array([pos+offset for offset,_ in est.particles[i]]).reshape(-1,3)
        vector,quality=np.zeros(3),0.
        if self.previous is not None:
            last,start,old,was_seen=self.previous
            elapsed=(stamp-last)*dt
            if seen and was_seen and 0.<elapsed<=1.:
                if self.mode=='tracer':
                    vector,quality=tracer_velocity(old,particles,pos,elapsed)
                else:
                    command=np.mean([u[i] for u in sent[last+1:stamp+1]],axis=0)
                    vector=(pos-start)/elapsed-speed*command
                    quality=1.
        self.previous=stamp,pos.copy(),particles,seen
        self.cached=vector,quality
        return self.cached

    def channels(self,est,i,stamp,sent,speed,dt,delta,normal,truth=None):
        vector=np.zeros(3)
        quality=0.
        if self.mode.startswith('oracle'):
            if truth is None:
                raise ValueError('oracle needs present simulated velocity')
            vector,quality=truth,1.
        elif self.mode in ('drift','tracer'):
            vector,quality=self.camera(est,i,stamp,sent,speed,dt)
        if truth is not None:
            self.n+=1
            if quality:
                self.valid+=1
                self.err2+=float(np.sum((vector-truth)**2))
                self.truth_energy+=float(np.sum(truth**2))
                norm=np.linalg.norm(vector)*np.linalg.norm(truth)
                if norm>1.e-8:
                    self.angled+=1
                    self.cosine+=float(np.dot(vector,truth)/norm)
        local=np.zeros(3)
        if quality:
            if self.mode=='oracle_speed':
                local[0]=np.linalg.norm(vector)
            else:
                local=in_action_frame(vector,delta,normal)
        return np.r_[np.arcsinh(local/SCALE_MM_S),quality].astype(np.float32)
