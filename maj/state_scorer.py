"""Optional PyTorch residual scorer shared by the F and V research cells."""
from dataclasses import dataclass
from random import Random

import torch
from riichienv import ActionType as T
from torch import nn
from torch.nn import functional as fn

from .efficiency import RED, softmax
from .full_discard import OFFENSE_FEATURES
from .visible_state import CHANNELS, KINDS, SCALARS, encode
from .wait_scaling import ScalingPolicy


class ResidualScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(CHANNELS, 8, 1)
        self.local = nn.Conv1d(8, 8, 3, padding=1)
        self.mix = nn.Conv1d(8, 8, 1)
        inputs = len(OFFENSE_FEATURES) + KINDS + 2 + SCALARS + 16
        self.head = nn.Sequential(nn.Linear(inputs, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, planes, context, features, tiles):
        state = torch.relu(self.input(planes))
        state = torch.relu(state + self.mix(torch.relu(self.local(state))))
        # Each candidate sees its tile column plus a pooled summary of the other columns.
        local = state.gather(2, tiles[:, None, :].expand(-1, 8, -1)).transpose(1, 2)
        common = torch.cat((context, state.mean(2)), dim=1)
        common = common[:, None, :].expand(-1, tiles.shape[1], -1)
        identity = fn.one_hot(tiles, KINDS).to(features.dtype)
        return self.head(torch.cat((features, identity, local, common), dim=-1)).squeeze(-1)


class LookaheadScorer(ResidualScorer):
    """Keep V's entire initial score while learning two extra visible draw coefficients."""
    def __init__(self):
        super().__init__()
        self.draw_weights=nn.Parameter(torch.zeros(2))

    def forward(self,planes,context,features,tiles):
        return super().forward(planes,context,features[:,:,:-2],tiles)+features[:,:,-2:] @ self.draw_weights


@dataclass
class Sample:
    planes: torch.Tensor
    context: torch.Tensor
    features: torch.Tensor
    tiles: torch.Tensor
    base: list
    chosen: int
    hand: tuple


def candidate_input(d, options):
    features, kinds = [], []
    for index, row, tie in options:
        declaration = d.legal[index].action_type == T.Riichi
        # discard_options embeds the physical discard's legal index in its tie-break.
        tile = d.legal[-tie[2] if declaration else index].tile
        kinds.append(tile // 4)
        features.append((*row, float(tile in RED), float(declaration)))
    return torch.tensor(features, dtype=torch.float32), torch.tensor(kinds, dtype=torch.long)


class StatePolicy(ScalingPolicy):
    @classmethod
    def create(cls, network, cell, temperature, seed=None):
        if cell not in ('F','V','L'):
            raise ValueError('Expected F, V or L')
        p = cls.load('wait_value.json')
        p.network = network
        p.cell = cell
        p.temperature = temperature
        p.rng = None if seed is None else Random(seed)
        p.compare_chi_shapes = True
        p.samples = []
        p.zero_state = torch.zeros(CHANNELS, KINDS), torch.zeros(SCALARS)
        return p

    def choose(self, d, options, base):
        if self.cell in ('V','L'):
            planes, scalars = encode(d)
            state = torch.tensor(planes), torch.tensor(scalars)
        else:
            state = self.zero_state
        features,tiles = candidate_input(d, options)
        if self.cell=='L':
            from .visible_lookahead import candidate_lookahead
            extra=torch.tensor(candidate_lookahead(d,options),dtype=features.dtype)
            features=torch.cat((features,extra),dim=1)
        with torch.no_grad():
            delta = self.network(state[0][None],state[1][None],features[None],tiles[None])[0].tolist()
        scores = [b+x for b,x in zip(base,delta,strict=True)]
        probs = softmax(scores,self.temperature)
        if d.trace is not None:
            d.trace.scores.update((o[0],v) for o,v in zip(options,scores,strict=True))
            d.trace.temperature = self.temperature
            d.trace.probabilities.update((o[0],v) for o,v in zip(options,probs,strict=True))
        if self.rng is None:
            return max(range(len(options)), key=lambda j:(scores[j],options[j][2]))
        chosen = self.rng.choices(range(len(options)),weights=probs,k=1)[0]
        if len(options)>1:
            self.samples.append(Sample(*state,features,tiles,base,chosen,
                                       (d.round_wind,d.hand_index,d.honba,d.dealer)))
        return chosen


def loss_for_game(model, samples, rewards, temperature):
    batch=len(samples)
    if not batch:
        return None, 0., 0.
    n=max(len(s.base) for s in samples)
    planes=torch.stack([s.planes for s in samples])
    context=torch.stack([s.context for s in samples])
    features=torch.zeros(batch,n,samples[0].features.shape[-1])
    tiles=torch.zeros(batch,n,dtype=torch.long)
    base=torch.full((batch,n),-torch.inf,dtype=torch.float64)
    for i,s in enumerate(samples):
        size=len(s.base)
        features[i,:size]=s.features
        tiles[i,:size]=s.tiles
        base[i,:size]=torch.tensor(s.base,dtype=torch.float64)
    logits=(base+model(planes,context,features,tiles))/temperature
    lp=logits.log_softmax(dim=1)
    chosen=torch.tensor([s.chosen for s in samples])
    returns=torch.tensor([rewards[s.hand] for s in samples],dtype=torch.float64)
    loss=-(lp[torch.arange(batch),chosen]*returns).sum()
    with torch.no_grad():
        probs=lp.exp()
        entropy=-(probs*lp.nan_to_num(neginf=0)).sum().item()
        top2=probs.topk(2,dim=1).values.sum().item()
    return loss, entropy, top2
