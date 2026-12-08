"""Fixed-budget learner-seat Double DQN with reproducible replay and target checkpoints."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
from random import Random
from statistics import mean
from time import monotonic

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector,vector_to_parameters

from maj.double_dqn import DQNPolicy, transitions, update
from maj.environment import engine,run_match
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.train_state_policy import ROOT,atomic_save,initialize,initialize_net,worker_network
from scripts.train_wait_scaling import frozen,read,reconcile,write_json


def play(job):
    weights,wall,seat,names,epsilon=job
    net=worker_network()
    vector_to_parameters(torch.from_numpy(weights.copy()),net.parameters())
    actor=DQNPolicy.from_network(net.eval(),frozen('wait-value').temperature,2*wall,epsilon)
    agents=[frozen(name) for name in names]
    agents.insert(seat,actor)
    game=engine(wall)
    result=run_match(game,wall,agents)
    log=game.mjai_log
    starts=[v for v in log if v['type']=='start_kyoku']
    if not 0<len(starts)<1024:
        raise ValueError('Bad source wall spacing')
    rank=result['ranks'][seat]
    rows=transitions(actor.samples,starts,result['scores'][seat],rank,seat)
    return rows,dict(hands=len(starts),place=rank,points=result['scores'][seat],explored=actor.explored,
                     **{k:v for k,v in count_outcomes(log,seat).items() if k in ('wins','deal_ins')})


class Trajectory:
    def __init__(self,folder,rep,cfg):
        self.cfg,self.rep,self.folder=cfg,rep,folder
        folder.mkdir(exist_ok=True,parents=True)
        self.online,self.target=initialize_net(rep),initialize_net(rep)
        self.opt=torch.optim.Adam(self.online.parameters(),lr=cfg['learning_rate'])
        self.rng=Random(320032+rep)
        self.replay=deque(maxlen=cfg['capacity'])
        self.step=self.updates=self.seen=0
        self.temp=frozen('wait-value').temperature
        if (folder/'latest.pt').exists():
            cp=torch.load(folder/'latest.pt',weights_only=True)
            self.online.load_state_dict(cp['model'])
            self.target.load_state_dict(cp['target'])
            self.opt.load_state_dict(cp['optimizer'])
            self.rng.setstate(cp['rng'])
            self.replay.extend(cp['replay'])
            self.step,self.updates,self.seen=cp['step'],cp['updates'],cp['seen']
        else:
            self.save()
        reconcile(folder/'metrics.jsonl',self.step,cfg['batch'])

    def save(self):
        inference=dict(model=self.online.state_dict(),temperature=self.temp,step=self.step)
        if self.step in self.cfg['snapshot_steps']:
            atomic_save(inference,self.folder/f'checkpoint-{self.step:05}.pt')
        state=dict(**inference,target=self.target.state_dict(),optimizer=self.opt.state_dict(),
                   rng=self.rng.getstate(),updates=self.updates,seen=self.seen,replay=list(self.replay))
        atomic_save(state,self.folder/'latest.pt')

    def batch(self,pool):
        cfg=self.cfg
        started=monotonic()
        epsilon=cfg['epsilon_start']+(cfg['epsilon_end']-cfg['epsilon_start'])*min(1.,self.step/cfg['epsilon_decay'])
        weights=parameters_to_vector(self.online.parameters()).detach().numpy()
        jobs=[]
        for i in range(self.step,self.step+cfg['batch']):
            wall=(cfg['training_blocks'][self.rep]+i)*cfg['wall_stride']
            names=Random(2*wall+1).choices(cfg['opponents'],k=3)
            jobs.append((weights,wall,i%4,names,epsilon))
        outcomes=[]
        count=0
        for rows,stats in pool.map(play,jobs,chunksize=1):
            self.replay.extend(rows)
            outcomes.append(stats)
            count+=len(rows)
        self.step+=len(outcomes)
        self.seen+=count
        losses=[]
        targets=[]
        if len(self.replay)>=cfg['warmup']:
            memory=list(self.replay)
            for _ in range(cfg['updates_per_batch']):
                sample=self.rng.sample(memory,cfg['minibatch'])
                loss,target=update(self.online,self.target,self.opt,sample,cfg)
                self.updates+=1
                losses.append(loss)
                targets.append(target)
                if self.updates%cfg['target_sync']==0:
                    self.target.load_state_dict(self.online.state_dict())
        metrics=dict(hanchan=self.step,rep=self.rep,cell='D',epsilon=epsilon,new_transitions=count,
                     total_transitions=self.seen,buffer=len(self.replay),updates=self.updates,
                     replay_draws=self.updates*cfg['minibatch'],target_syncs=self.updates//cfg['target_sync'],
                     explored=sum(s['explored'] for s in outcomes),mean_place=mean(s['place'] for s in outcomes),
                     mean_points=mean(s['points'] for s in outcomes),hands=sum(s['hands'] for s in outcomes),
                     wins=sum(s['wins'] for s in outcomes),deal_ins=sum(s['deal_ins'] for s in outcomes),
                     huber_loss=mean(losses) if losses else None,mean_absolute_target=mean(targets) if targets else None,
                     seconds=monotonic()-started)
        with (self.folder/'metrics.jsonl').open('a') as dest:
            dest.write(json.dumps(metrics,allow_nan=False,separators=(',',':'))+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/double_dqn.json')
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--stop',type=int,default=16384)
    args=parser.parse_args()
    initialize()
    cfg=read(args.config)
    stop=min(args.stop,cfg['budget'])
    if stop%cfg['batch'] or cfg['warmup']<cfg['minibatch']:
        raise ValueError('Invalid batch configuration')
    args.root.mkdir(parents=True,exist_ok=True)
    files=[ROOT/'uv.lock',*sorted((ROOT/'maj').glob('*.py')),*sorted((ROOT/'data/policies').glob('*.json')),
           Path(__file__),ROOT/'scripts/train_state_policy.py',ROOT/'scripts/train_wait_scaling.py',ROOT/'scripts/fit_deal_in_penalty.py']
    manifest=dict(config=cfg,hashes={str(p.resolve().relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
                  parameters=sum(p.numel() for p in initialize_net(0).parameters()))
    path=args.root/'manifest.json'
    if path.exists() and read(path)!=manifest:
        raise ValueError('Run manifest differs from saved run')
    write_json(path,manifest)
    runs=[Trajectory(args.root/f'D{rep}',rep,cfg) for rep in range(len(cfg['training_blocks']))]
    method='fork' if platform.system()=='Linux' else 'spawn'
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context(method)) as pool:
        while min(r.step for r in runs)<stop:
            step=min(r.step for r in runs)
            for run in runs:
                if run.step==step:
                    run.batch(pool)
                    if run.step%256==0 or run.step in cfg['snapshot_steps'] or run.step==stop:
                        run.save()
            if (step+cfg['batch'])%256==0:
                print('Completed',step+cfg['batch'],'hanchan per trajectory',flush=True)


if __name__=='__main__':
    main()
