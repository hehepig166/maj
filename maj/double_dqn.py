"""Visible-state Double DQN inference and learner-seat transition construction."""
import math
import struct
import zlib

import numpy as np
import torch

from .state_scorer import StatePolicy, candidate_input
from .visible_state import CHANNELS, KINDS, SCALARS, encode


def prior(scores, temperature):
    best = max(scores)
    return [(2 / math.pi) * math.atan((score - best) / temperature) for score in scores]


def pack_state(planes, context, features, tiles, base):
    # Exact float32 round trip, including the original visible river chronology.
    return zlib.compress(b''.join((struct.pack('<HH',len(tiles),features.shape[1]),
                         planes.numpy().astype('<f4',copy=False).tobytes(),
                         context.numpy().astype('<f4',copy=False).tobytes(),
                         features.numpy().astype('<f4',copy=False).tobytes(),
                         tiles.numpy().astype('u1').tobytes(),np.asarray(base,dtype='<f4').tobytes())),1)


def unpack(raw):
    blob = zlib.decompress(raw)
    count,dim = struct.unpack_from('<HH',blob)
    def read(offset,n,dtype):
        return np.frombuffer(blob,dtype=dtype,count=n,offset=offset)
    plane = read(4,CHANNELS*KINDS,'<f4').reshape(CHANNELS,KINDS)
    pos = 4+plane.nbytes
    ctx = read(pos,SCALARS,'<f4')
    feats = read(pos+ctx.nbytes,count*dim,'<f4').reshape(count,dim)
    pos += ctx.nbytes+feats.nbytes
    return plane,ctx,feats,read(pos,count,'u1'),read(pos+count,count,'<f4')


class DQNPolicy(StatePolicy):
    @classmethod
    def from_network(cls, network, temperature, seed=None, epsilon=0.):
        actor = cls.create(network,'V',temperature,seed)
        actor.epsilon = epsilon
        actor.explored = 0
        return actor

    def choose(self, d, options, scores):
        if len(options)==1:
            return 0
        planes,context = [torch.tensor(x,dtype=torch.float32) for x in encode(d)]
        features,tiles = candidate_input(d,options)
        base = prior(scores,self.temperature)
        with torch.no_grad():
            residual = self.network(planes[None],context[None],features[None],tiles[None])[0].tolist()
        values = [q+b for q,b in zip(residual,base,strict=True)]
        choice = max(range(len(options)),key=lambda i:(values[i],options[i][2]))
        if self.rng is not None:
            if self.rng.random()<self.epsilon:
                choice=self.rng.randrange(len(options))
                self.explored+=1
            key=(d.round_wind,d.hand_index,d.honba,d.dealer)
            # Put the inference tie-break winner first for the replay argmax as well.
            order=sorted(range(len(options)),key=lambda i:options[i][2],reverse=True)
            packed=pack_state(planes,context,features[order],tiles[order],[base[i] for i in order])
            self.samples.append((key,packed,order.index(choice)))
        if d.trace is not None:
            d.trace.scores.update((o[0],v) for o,v in zip(options,values,strict=True))
        return choice


def transitions(samples, starts, final_score, final_place, seat):
    """Credit intervening settlements to the preceding actionable learner state."""
    if not samples:
        return []
    scores = [s['scores'][seat] for s in starts]+[final_score]
    hand = {('ESWN'.index(s['bakaze']),s['kyoku']-1,s['honba'],s['oya']):i for i,s in enumerate(starts)}
    if len(hand)!=len(starts):
        raise ValueError('Repeated hand key')
    settled = [max(-2.,min(2.,(b-a)/8000)) for a,b in zip(scores,scores[1:])]
    result = []
    for i,(key,state,action) in enumerate(samples):
        successor = samples[i+1] if i+1<len(samples) else None
        end = hand[successor[0]] if successor else len(starts)
        begin = hand[key]
        if end<begin:
            raise ValueError('Out-of-order learner decisions')
        reward = sum(settled[begin:end])
        if successor is None:
            reward+=.25*(2.5-final_place)
        result.append((state,action,reward,successor[1] if successor else None))
    return result


def batch_inputs(states):
    decoded=[unpack(s) for s in states]
    count=max(len(s[3]) for s in decoded)
    features=np.zeros((len(states),count,decoded[0][2].shape[1]),dtype=np.float32)
    tiles=np.zeros((len(states),count),dtype=np.int64)
    base=np.full((len(states),count),-np.inf,dtype=np.float32)
    for i,(_,_,f,t,b) in enumerate(decoded):
        n=len(t)
        features[i,:n],tiles[i,:n],base[i,:n]=f,t,b
    return tuple(torch.from_numpy(a) for a in (np.stack([s[0] for s in decoded]),
                 np.stack([s[1] for s in decoded]),features,tiles,base))


def values(network, inputs):
    return network(*inputs[:-1])+inputs[-1]


def bellman(rewards, live, online, target, discount):
    out=rewards.clone()
    if len(live):
        greedy=online.argmax(dim=1,keepdim=True)
        out[live]+=discount*target.gather(1,greedy).squeeze(1)
    return out


def update(online,target,optimizer,samples,cfg):
    chosen=torch.tensor([t[1] for t in samples])
    prediction=values(online,batch_inputs([t[0] for t in samples])).gather(1,chosen[:,None]).squeeze(1)
    rewards=torch.tensor([t[2] for t in samples],dtype=torch.float32)
    live=[i for i,t in enumerate(samples) if t[3] is not None]
    with torch.no_grad():
        expected=rewards
        if live:
            future=batch_inputs([samples[i][3] for i in live])
            expected=bellman(rewards,live,values(online,future),values(target,future),cfg['discount'])
    loss=torch.nn.functional.smooth_l1_loss(prediction,expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(online.parameters(),cfg['gradient_cap'])
    optimizer.step()
    return loss.item(),expected.abs().mean().item()
