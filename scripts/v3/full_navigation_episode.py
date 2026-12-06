"""Closed-loop full-target simulation. Geodesics and physical truth are used only for scoring/training."""
from collections import deque
from functools import lru_cache
import json
from types import SimpleNamespace

import numpy as np
import torch

from marl.v3.candidate_q import CandidateQ, describe_moves
from marl.v3.flow_reward import current_cost
from marl.v3.junction_guidance import smooth_cost
from marl.v3.local_camera import observation, references, ProjectedLumen, ACTION_SETS, FEATURE_COUNT
from marl.v3.navigation_controls import VisualMPC, visual_choice, combined_command, OBS_SIZE
from marl.v3.local_flow_observation import LocalFlow, WIDTH as FLOW_WIDTH
from scripts.v3.full_navigation_panel import OUT, PROFILES, HORIZON, SWITCH_S
# Liveness arms only: extra time cost (per s) and a cost per hold after two consecutive holds.
LIVE_TIME_COST, LIVE_HOLD_COST, LIVE_FREE_HOLDS = .25, .15, 2
from scripts.v3.local_camera_pilot import (BaseTask,SceneBuilder,VesselGraph,LysisEpisode,attach_variation,
    TOL,bounded,clearance_costs,WaypointQ,WaypointActorCritic,training_batch)


@lru_cache(maxsize=12)
def scene_graph(key):
    scene=SceneBuilder(BaseTask(**json.loads(key)))
    return scene,VesselGraph(scene.probe)


def model(method,size,transfer=False,*,flow_mode=None):
    width=FEATURE_COUNT if transfer else OBS_SIZE
    if flow_mode is not None:
        if transfer or method!='dqn':
            raise ValueError('flow observation experiment uses single-cluster DQN')
        width+=FLOW_WIDTH
    if method in ('candidate_dqn','bounded_dqn'):
        return CandidateQ(width,size,correction_limit=.12 if method=='bounded_dqn' else None)
    if method=='ppo':
        return WaypointActorCritic(ACTION_SETS[size],width)
    return WaypointQ(centerline=True,action_ids=ACTION_SETS[size],observation_size=width)



# Lookahead along the centreline; equal to the forward candidate's stride so pursuit runs at full speed.
PURSUIT_LOOKAHEAD_MM=.7


class Carrot:
    """Monotone-progress pure pursuit on a polyline (as marl/pursuit_controllers._Pursuit)."""
    def __init__(self,points):
        keep=np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-9]
        self.points=points[keep]
        self.cum=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.points,axis=0),axis=1))]
        self.k=0;self.remaining=float(self.cum[-1])

    def __call__(self,pos):
        pts,cum=self.points,self.cum
        if len(pts)==1:
            self.remaining=0.;return pts[0]
        base=min(self.k,len(pts)-2)
        a=pts[base:min(base+40,len(pts)-1)];b=pts[base+1:base+1+len(a)]
        ab=b-a;t=np.clip(((pos-a)*ab).sum(1)/np.maximum((ab**2).sum(1),1e-12),0,1)
        j=int(np.argmin(np.linalg.norm(a+t[:,None]*ab-pos,axis=1)))
        self.k=base+j
        arc=cum[self.k]+t[j]*(cum[self.k+1]-cum[self.k])
        self.remaining=float(cum[-1]-arc)
        want=arc+PURSUIT_LOOKAHEAD_MM
        if want>=cum[-1]:
            return pts[-1]
        m=int(np.searchsorted(cum,want,side='right'))-1
        u=(want-cum[m])/max(cum[m+1]-cum[m],1e-12)
        return pts[m]+u*(pts[m+1]-pts[m])


# Sliding wall contact is unavoidable under magnetic actuation; when False it is costed and recorded but not terminal.
WALL_CONTACT_ENDS=True


def episode(row,flow,team,method,size,net,seed,*,ablation='none',training=False,max_steps=None,epsilon=0.,trace=False,diagnostics=False,on_step=None,on_decision=None,on_command=None,on_candidates=None,on_physics=None,on_wall_view=None,first_contact_ends=False,flow_mode=None,visual_features=None,visual_servo=None,action_ticks=5,lateral_scale=1.,active_speed_mm_s=None,image_guidance=None,candidate_transform=None,center_camera=None,reference_policy=None):
    if image_guidance is not None and (image_guidance not in ('target','forks','waypoints','pursuit') or team=='pair' or not first_contact_ends):
        raise ValueError('image guidance requires single-swarm first-contact routes')
    if training and image_guidance=='target':
        raise ValueError('camera training supports fork-centre or route-waypoint guidance')
    if action_ticks!=5 or lateral_scale!=1.:
        if team=='pair' or method not in ('rule','dqn') or size!=12 or not 0<action_ticks<=5 or not 0<lateral_scale<=1.:
            raise ValueError('modified reference timing and width require a single-cluster twelve-action comparison')
    if (visual_features is not None or visual_servo is not None) and team=='pair':
        raise ValueError('visual policy state is specific to a single cluster')
    if reference_policy is not None and (team == 'pair' or method != 'rule' or training
            or candidate_transform is not None):
        raise ValueError('A direct reference policy supplies the single-cluster reference externally')
    scene,g=scene_graph(json.dumps(row['task'],sort_keys=True))
    assert row['base']==scene.base_task_hash and np.array_equal(scene.targets,row['targets'])
    starts=scene.geometry[row['starts']]
    if image_guidance=='target':
        keys=[[target] for target in row['targets']]
    elif image_guidance=='forks':
        keys=[[node for node in path[1:-1] if g.degree[node]>=3]+[path[-1]]
              for path in row['paths']]
    else:
        # Waypoint stages; pursuit observes a carrot but keeps them for stage rewards.
        keys=[list(leg[1:]) or [target] for leg,target in zip(row['keys'],row['targets'])]
    live=getattr(center_camera,'live',False)
    if center_camera is not None:
        assert image_guidance in ('forks','waypoints','pursuit') and team!='pair' and size==12 and visual_features is None
        anchor=None
        last_stage=None
        min_gap=float('inf')
        central_time=up_time=up_progress=hold_drift=0.
        # Use the route only on the training/scoring side, to relax the centre
        # penalty near junctions or bends above 35 degrees.
        path=row['paths'][int(team[-1])]
        relaxed=set()
        for j,node in enumerate(path[1:-1],1):
            incoming=scene.geometry[node]-scene.geometry[path[j-1]]
            outgoing=scene.geometry[path[j+1]]-scene.geometry[node]
            if g.degree[node]>=3 or incoming@outgoing < .819*np.linalg.norm(incoming)*np.linalg.norm(outgoing):
                relaxed.add(node)
        if relaxed:
            nearest_relaxed=g.dist[:,list(relaxed)].min(axis=1)
        else:
            nearest_relaxed=np.full(g.n,np.inf)
    current_aware = row.get('reward_design') == 'current_preview'
    flow_reward = training and (current_aware or row.get('reward_design') == 'safety_preview')
    shaped = flow_reward or (training and row.get('reward_design') == 'stage_stable')
    ids={'single0':[0],'single1':[1],'pair':[0,1]}[team]
    if flow_mode is not None and (len(ids)!=1 or method!='dqn'):
        raise ValueError('flow observations require single-cluster DQN')
    flow_sensor=LocalFlow(flow_mode) if flow_mode is not None else None
    # Identical deadline for all methods and flows in a matched task; long routes retain time to finish.
    deadline=min(HORIZON,max(15.,8.+2.*(sum(row['length_mm'][i] for i in ids)+(row['release_s'][1] if team=='pair' else 0.))))
    if team=='pair':
        deadline = row.get('paired_deadline_s', deadline)
    if live:
        center_camera.begin(deadline)
    inlet,pulse,jump=PROFILES[flow]
    ep=LysisEpisode(2,scene.task.anatomy,scene.task.seed,horizon=deadline,tpg=False,shield=False,
                    navigation=True,flow_inlet_mm_s=inlet,dynamic_obstacle_count=scene.task.obstacles,
                    active_speed_mm_s=active_speed_mm_s,
                    env_factory=scene.env_factory(row['starts'],particle_positions=row.get('challenge_particles_mm')))
    try:
        attach_variation(ep,scene.task.variation,pulse,4)
        env=ep.env
        speed=env.config.robot_speed_mm_s
        dt=env.config.control_dt_s
        if image_guidance is None:
            ep.sensor.track=starts.copy()
        else:
            from marl.v3.biplane_lumen import BiplaneLumenCamera
            ep.sensor=BiplaneLumenCamera(env,ep.sensor.cam,scene.task.seed)
        # In the camera comparison goals are annotations on two calibrated projections.
        # XY and XZ share x, so back-projection is coordinate-wise pixel rounding.
        goals=[scene.geometry[leg] for leg in keys]
        if image_guidance is not None:
            pixel=ep.sensor.cam.pixel_mm
            goals=[np.rint(leg/pixel)*pixel for leg in goals]
        if image_guidance=='pursuit':
            # Pure-pursuit carrot on the known-map centreline, annotated at the same pixel resolution.
            carrots=[Carrot(np.rint(scene.geometry[path]/pixel)*pixel) for path in row['paths']]
        released = np.zeros(2,bool)
        releases = [None,None]
        simultaneous = row.get('release_protocol') == 'simultaneous'
        if simultaneous:
            gap = np.linalg.norm(env.positions_mm[0]-env.positions_mm[1])
            if row['release_s'] != [0.,0.] or gap < row['min_start_gap_mm'] or not np.isclose(gap,row['start_gap_mm']):
                raise ValueError('simultaneous release does not match the registered initial geometry')
        for i in (ids if simultaneous else ids[:1]):
            env.release(i)
            released[i] = True
            releases[i] = float(env.elapsed_s)
        measured_done=np.zeros(2,bool)
        reached=np.zeros(2,bool)
        key_idx=[0,0]; remaining=[0,0]
        normals=[np.array([0.,0.,1.]),np.array([0.,0.,1.])]
        refs=starts.copy()
        selected_offsets=np.zeros_like(refs) if visual_servo is not None else None
        histories=[deque(maxlen=4) for _ in range(2)]
        samples=[[] for _ in range(2)]
        pending=[None,None]
        tiles={}
        def camera_tile(p):
            tile=tuple(np.floor(p/18.).astype(int))
            if tile not in tiles:
                tiles[tile]=ProjectedLumen(scene.geometry,env.transport.ends,scene.healthy_radius,(np.asarray(tile)+.5)*18.)
            return tiles[tile]
        rng=np.random.default_rng(seed)
        mpcs=[VisualMPC(speed),VisualMPC(speed)]
        independent = ablation == 'independent'
        if independent and (team != 'pair' or training or trace or method not in ('rule','mpc')):
            raise ValueError('Independent actuation is a paired classical diagnostic only')
        sent=[np.zeros((2,3))]
        history_trace=[]
        walls=particles=conflict_s=0.
        particle_events=0
        steps=0; jumped=False; switch_dist={}; back={}; recovery={}; ratio_s=ratio_max=0.; ratio_time=0.
        previous_geo=np.asarray(row['length_mm']).copy()
        last_move=[None,None]
        last_key=[None,None]
        exit_idx=[0,0]
        decision_geo=previous_geo.copy()
        prev_ends=env.transport.ends[env.edges[:2]].copy()
        _, initial_radius, initial_radial, prev_fraction = env.transport.coordinates(env.positions_mm[:2],env.edges[:2],env.solution)
        previous_gap = initial_radius - initial_radial - env.body_radius[:2]
        had_contact = False
        prev_len=env.transport.length[env.edges[:2]].copy()
        mask=np.ones(size,bool)
        used_actions=np.zeros((2,size),int)
        arrivals=[None,None]
        branch=env.tree.branch_ids
        targets=np.asarray(row['targets'])
        def flush(i,h=None):
            if pending[i] is None:
                return
            old,a,rew,duration=pending[i]
            samples[i].append((old,mask,a,rew,old if h is None else h,mask,0. if h is None else .995**duration))
            pending[i]=None
        post_arrival_wall = np.zeros(2)
        on_peer_command_wall = np.zeros(2)
        total_wall = np.zeros(2)
        incompatible_s = 0.
        dual_active_s = 0.
        while True:
            now=env.elapsed_s
            if flow=='jump' and not jumped and now+1e-9>=SWITCH_S:
                ep.var.flow_mean*=jump; jumped=True
                switch_dist={i:previous_geo[i] for i in ids if released[i] and not reached[i]}
                back={i:0. for i in switch_dist}
            est=ep.observe()
            if team=='pair' and not released[1] and now+1e-9>=row['release_s'][1] and est.measured_axes[0].all() and np.linalg.norm(est.pos[0]-starts[1])>=2.5:
                released[1]=True; releases[1]=float(now); env.release(1)
            requests=np.zeros((2,3))
            stamp=round(est.frame_time_s/dt)
            for i in ids:
                if not released[i] or measured_done[i]:
                    continue
                pos=est.pos[i]
                goal=goals[i][key_idx[i]]
                if est.measured_axes[i].all() and np.linalg.norm(goal-pos)<=TOL:
                    if key_idx[i]+1<len(keys[i]):
                        key_idx[i]+=1; goal=goals[i][key_idx[i]]; remaining[i]=0
                    elif not first_contact_ends:
                        measured_done[i]=True; flush(i); continue
                if remaining[i]<=0:
                    if image_guidance=='pursuit':
                        goal=carrots[i](pos)
                        if center_camera is not None:
                            center_camera.route_remaining=carrots[i].remaining
                    view=(camera_tile(pos) if image_guidance is None else ep.sensor.acquisitions[est.frame_time_s])
                    base=observation(goal,pos,est.vel[i],sent[stamp][i],est.measured_axes[i],
                                     now-est.frame_time_s,view.rays(pos),est.particles[i])
                    if ablation=='no_particles':
                        base[21:FEATURE_COUNT]=0.
                    if ablation=='no_command':
                        base[6:9]=0.
                    peer=np.zeros(7,np.float32); j=1-i
                    if released[j] and est.measured_axes[j].all() and np.linalg.norm(est.pos[j]-pos)<=6. and ablation!='no_peer':
                        peer[:]=np.r_[1.,est.pos[j]-pos,est.vel[j]-est.vel[i]]
                    obs=np.r_[base,peer]
                    transfer=method.startswith('old_')
                    if reference_policy is not None:
                        moves = np.asarray(reference_policy(obs, view.local_masks(pos), pos, goal))[None]
                        if moves.shape != (1, 3) or not np.isfinite(moves).all():
                            raise ValueError('A direct reference must be a finite three-dimensional offset')
                    else:
                        moves,normals[i]=references(goal-pos,normals[i],size)
                        if lateral_scale!=1.:
                            slots=obs[21:FEATURE_COUNT].reshape(-1,7)
                            close_particle=np.any((slots[:,0]>0) & (np.linalg.norm(slots[:,1:4],axis=1)<.9))
                            if not close_particle:
                                moves[3:11]=moves[0]+lateral_scale*(moves[3:11]-moves[0])
                        if candidate_transform is not None:
                            moves = candidate_transform(obs, moves, view.local_masks(pos), pos, goal)
                    features = base if transfer else obs
                    if visual_features is not None:
                        if hasattr(visual_features, 'set_context'):
                            next_index = key_idx[i] + 1
                            available = next_index < len(keys[i])
                            next_goal = goals[i][next_index] if available else goal
                            visual_features.set_context(next_goal - pos, available)
                        features=visual_features(obs,moves,view.local_masks(pos),pos,now)
                    if center_camera is not None:
                        if last_stage!=key_idx[i]:
                            anchor=None
                        features=center_camera.observe(obs,moves,view,est,i,stamp,sent,speed,dt,anchor,action_ticks)
                        last_stage=key_idx[i]
                    if flow_sensor is not None:
                        truth=None
                        if not training or flow_mode.startswith('oracle'):
                            truth=env.transport.velocity_mm_s(env.positions_mm[i:i+1],env.edges[i:i+1],
                                                              env.solution)[0]*ep.var.q(now)
                        extra=flow_sensor.channels(est,i,stamp,sent,speed,dt,goal-pos,normals[i],truth)
                        features=np.concatenate((obs,extra))
                    if method in ('candidate_dqn','bounded_dqn'):
                        projected = describe_moves(obs, moves, speed, 5*dt, env.config.robot_radius_mm)
                        features = np.concatenate((obs,projected.ravel()))
                    histories[i].append(features)
                    h=np.stack([histories[i][0]]*(4-len(histories[i]))+list(histories[i]))
                    if on_wall_view is not None:
                        on_wall_view(view, pos)
                    if reference_policy is not None:
                        action = 0
                    elif method=='rule':
                        action=visual_choice(obs,moves)
                    elif method=='mpc':
                        action=mpcs[i].choose(obs,moves,stamp)
                    elif training and method in ('dqn','candidate_dqn','bounded_dqn') and rng.random()<epsilon:
                        action=int(rng.integers(size))
                    else:
                        with torch.no_grad():
                            prediction=net(torch.from_numpy(h[None]),torch.from_numpy(mask[None]))
                        logits=(prediction[0] if method.endswith('ppo') else prediction)[0]
                        if ablation=='eight':
                            logits=logits.clone()
                            logits[[a for a,idx in enumerate(ACTION_SETS[12]) if idx not in ACTION_SETS[8]]]=-torch.inf
                        action=int(rng.choice(size,p=logits.softmax(-1).numpy())) if training and method=='ppo' else logits.argmax().item()
                    if on_candidates is not None:
                        on_candidates(i, moves, goal, pos)
                    if on_decision is not None:
                        on_decision(now, i, h, action, key_idx[i])
                    if training:
                        flush(i,h)
                        penalty=0.
                        if shaped:
                            penalty=smooth_cost(last_move[i],moves[action],last_key[i],key_idx[i],obs,
                                                decision_geo[i]-previous_geo[i])
                            last_move[i]=moves[action].copy()
                            last_key[i]=key_idx[i]
                            decision_geo[i]=previous_geo[i]
                        if live and action==11 and center_camera.hold_run>=LIVE_FREE_HOLDS:
                            penalty+=LIVE_HOLD_COST
                        pending[i]=[h,action,-penalty,0]
                    if visual_servo is not None:
                        selected_offsets[i]=moves[action]
                    refs[i]=pos+moves[action]
                    if center_camera is not None:
                        if action==11:
                            if anchor is None:
                                anchor=pos.copy()
                            refs[i]=anchor
                            hold_drift=max(hold_drift,float(np.linalg.norm(pos-anchor)))
                        else:
                            anchor=None
                    remaining[i]=action_ticks; used_actions[i,action]+=1
                remaining[i]-=1
                if visual_servo is None:
                    requests[i]=bounded(4.*(refs[i]-pos)-.15*est.vel[i])
                else:
                    requests[i]=bounded(visual_servo(pos, est.vel[i], est.measured_axes[i], sent[stamp][i],
                                                     goal, refs[i], selected_offsets[i], now, est.frame_time_s, speed))
            command=combined_command(requests,released & ~measured_done,'average' if ablation=='average' else 'priority')
            applied = requests.copy() if independent else np.tile(command,(2,1))
            if on_command is not None:
                on_command(now, ep, est, requests, command, measured_done)
            sent.append(applied)
            if center_camera is not None:
                before_edge=env.edges[ids[0]]
            before=env.positions_mm[:2].copy()
            active=env.active[:2].copy()
            velocity=env.transport.velocity_mm_s(before,env.edges[:2],env.solution)*ep.var.q(now)
            ratio=np.linalg.norm(velocity[active],axis=1)/speed
            if len(ratio):
                ratio_s+=ratio.sum()*dt; ratio_time+=len(ratio)*dt; ratio_max=max(ratio_max,float(ratio.max()))
            if flow_reward:
                tangent = env.transport.direction[env.edges[:2]]
                edge_flow = np.sum(velocity * tangent, axis=1)
            ep.spacing.begin_step()
            _,_,term,trunc,info=env.step(ep.var.actuate(applied))
            ep.spacing.end_step(); ep.var.observe_outcome(info)
            wall=info['wall_contact_s']; part=info['particle_contact_s']
            collision=bool((WALL_CONTACT_ENDS and np.any(np.asarray(wall)[ids]>0)) or np.any(np.asarray(part)[ids]>0)
                           or np.any(np.asarray(info['particle_collision_events'])[ids]>0)) if first_contact_ends else False
            if diagnostics:
                total_wall += wall
                post_arrival_wall += np.asarray(wall) * reached
                # A cluster remains in the plant after the camera marks its route complete.
                peer_command = measured_done & active & np.any(requests[::-1] != 0, axis=1)
                on_peer_command_wall += np.asarray(wall) * peer_command
                if active.all():
                    duration = info['step_duration_s']
                    dual_active_s += duration
                    a, b = requests
                    if a@b < .5*np.linalg.norm(a)*np.linalg.norm(b):
                        incompatible_s += duration
            walls+=sum(wall);particles+=sum(part)
            particle_events+=int(sum(info["particle_collision_events"]))
            if trace:
                history_trace.append(np.r_[now,active,requests.ravel(),command,(env.positions_mm[:2]-before).ravel()])
            ends=env.transport.ends[env.edges[:2]]
            _,radius,radial,u=env.transport.coordinates(env.positions_mm[:2],env.edges[:2],env.solution)
            length=env.transport.length[env.edges[:2]]
            geo=np.minimum(g.dist[ends[:,0],targets]+u*length,g.dist[ends[:,1],targets]+(1-u)*length)
            if center_camera is not None:
                i=ids[0]
                clearance=radius[i]-radial[i]-env.body_radius[i]
                min_gap=min(min_gap,float(clearance))
                fraction=radial[i]/max(radius[i],1.e-6)
                duration=float(info['step_duration_s'])
                central_time+=duration*(fraction<=.50)
                near_bend=min(nearest_relaxed[ends[i,0]]+u[i]*length[i],
                              nearest_relaxed[ends[i,1]]+(1-u[i])*length[i])<=.75
                centre_cost=duration*(.25 if near_bend else 1.)*max(0.,(fraction-.50)/.50)**2
                start_edge=before_edge
                a,b=env.transport.ends[start_edge]
                orientation=np.sign(g.dist[a,targets[i]]-g.dist[b,targets[i]])
                if orientation*(env.transport.direction[start_edge]@velocity[i]) < -1.e-6:
                    up_time+=duration
                    up_progress+=previous_geo[i]-geo[i]
            same_branch=branch[ends[:,0]]==branch[targets]
            hits=env.active[:2] & same_branch & (geo<=TOL) & (np.linalg.norm(env.positions_mm[:2]-scene.geometry[targets],axis=1)<=TOL)
            success_step=hits & ~reached
            if collision:
                success_step[:]=False
                hits[:]=False
            reached |= hits
            for i in np.flatnonzero(success_step):
                arrivals[i]=float(env.elapsed_s)
            lost=bool(any(released & ~env.active[:2]))
            new_conflict=ep.spacing.pair_violation_s-conflict_s
            conflict_s=ep.spacing.pair_violation_s
            if on_physics is not None:
                on_physics(env, info, geo, velocity)
            if on_step is not None:
                on_step(env, wall, new_conflict)
            if training:
                gap = radius - radial - env.body_radius[:2]
                risks = clearance_costs(env, 2, gap)
                near = risks.sum(axis=0)
                contact = bool(np.any(wall) or np.any(part) or np.any(info["particle_collision_events"]))
            for i in ids:
                if i in switch_dist and i not in recovery:
                    back[i]=max(back[i],float(geo[i]-switch_dist[i]))
                    if geo[i]<=switch_dist[i]-.02 or hits[i]:
                        recovery[i]=float(env.elapsed_s-SWITCH_S)
                if pending[i] is not None:
                    p=pending[i]
                    rew=(previous_geo[i]-geo[i]-.04*dt-2.*(wall[i]+part[i])-dt*near[i]-new_conflict
                         +6.*success_step[i]-8.*lost)
                    if center_camera is not None:
                        rew-=centre_cost
                    if live:
                        rew-=LIVE_TIME_COST*dt
                    if shaped:
                        key=keys[i][key_idx[i]]
                        prev=min(g.dist[prev_ends[i,0],key]+prev_fraction[i]*prev_len[i],
                                 g.dist[prev_ends[i,1],key]+(1-prev_fraction[i])*prev_len[i])
                        cur=min(g.dist[ends[i,0],key]+u[i]*length[i],
                                g.dist[ends[i,1],key]+(1-u[i])*length[i])
                        rew+=.65*(prev-cur)
                        if flow_reward:
                            a,b = prev_ends[i]
                            orientation = np.sign(g.dist[a,key] - g.dist[b,key])
                            along = edge_flow[i] * orientation if current_aware else 0.
                            local_speed = np.linalg.norm(velocity[i]) if current_aware else 0.
                            rew -= current_cost(along, local_speed,
                                                speed, prev-cur, dt, previous_gap[i], gap[i],
                                                radius[i]-env.body_radius[i], risks[1,i])
                            # All active decisions share the first breach, including a finished partner's contact.
                            rew -= 4. * (contact and not had_contact)
                            rew -= 2. * info["particle_collision_events"][i]
                            if measured_done[1-i]:
                                rew -= 2. * (wall[1-i] + part[1-i])
                        exits=() if image_guidance=='forks' else row['exit_stations'][i]
                        if exit_idx[i]<len(exits):
                            checkpoint=exits[exit_idx[i]]
                            dist=min(g.dist[ends[i,0],checkpoint]+u[i]*length[i],
                                     g.dist[ends[i,1],checkpoint]+(1-u[i])*length[i])
                            if env.active[i] and branch[ends[i,0]]==branch[checkpoint] and dist<=TOL:
                                rew+=1.
                                exit_idx[i]+=1
                    p[2]+=.995**p[3]*rew; p[3]+=1
            if shaped:
                prev_ends,prev_fraction,prev_len=ends,u,length
            if flow_reward:
                previous_gap = gap
                had_contact |= contact
            previous_geo=geo
            steps+=1
            success=bool(reached[ids].all() and not lost)
            if collision or success or lost or term or trunc or (max_steps and steps>=max_steps):
                break
        for i in ids:
            flush(i)
        tr=[v for i in ids for v in samples[i]]
        owners=[i for i in ids for v in samples[i]]
        fit_stats = {}
        if training:
            fit_stats = dict(learning_decisions=len(tr), decision_reward_sum=float(sum(t[3] for t in tr)))
        if training and method=='ppo' and tr:
            tr=training_batch(SimpleNamespace(transitions=tr,owners=owners,policy=net),.95)
        out=dict(task=row['id'],anatomy=scene.task.anatomy,kind=row['kind'],deployment=row['mode'],
                 novel=row['novel_anatomy'],flow=flow,team=team,method=method,size=size,ablation=ablation,
                 safe=bool(success and walls<=1.e-12 and particles<=1.e-12 and particle_events==0),
                 success=success,time_s=float(env.elapsed_s if success else deadline),deadline_s=deadline,steps=steps,
                 wall_s=float(walls),particle_s=float(particles),particle_events=particle_events,lost=lost,conflict=bool(conflict_s>1.e-12) if team=='pair' else None,
                 violation_s=float(conflict_s),release_s=releases,arrival_s=arrivals,action_counts=used_actions.tolist(),
                 back_mm=list(back.values()),recovery_s=[recovery.get(i) for i in switch_dist],
                 ratio_mean=ratio_s/max(ratio_time,1.e-9),ratio_max=ratio_max,up_mm=[row['up_mm'][i] for i in ids])
        if center_camera is not None:
            out.update(min_gap_mm=min_gap,central_s=central_time,upstream_s=up_time,
                       upstream_progress_mm=up_progress,hold_drift_mm=hold_drift,
                       final_route_mm=float(previous_geo[ids[0]]))
        out.update(fit_stats)
        if flow_sensor is not None and not training:
            out.update(flow_decisions=flow_sensor.n,flow_valid=flow_sensor.valid,
                       flow_squared_error=flow_sensor.err2,flow_cosine_sum=flow_sensor.cosine,
                       flow_angle_samples=flow_sensor.angled,flow_truth_energy=flow_sensor.truth_energy)
        if first_contact_ends:
            out['ending']=('collision' if collision else 'success' if success else 'lost' if lost else
                           'timeout' if trunc else 'environment_end' if term else 'budget_cut')
            out['elapsed_s']=float(env.elapsed_s)
        if diagnostics:
            out.update(post_arrival_wall_s=post_arrival_wall.tolist(), wall_by_cluster_s=total_wall.tolist(),
                       finished_with_peer_command_wall_s=on_peer_command_wall.tolist(),
                       incompatible_requests_s=float(incompatible_s), dual_active_s=float(dual_active_s),
                       camera_finished=measured_done.tolist())
        return out,tr,np.array(history_trace,np.float32)
    finally:
        ep.close()
