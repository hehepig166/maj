"""Train an entropy-controlled discard policy and confirm one frozen checkpoint."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean, stdev

from riichienv import calculate_shanten
from riichienv.convert import tid_to_mjai
from maj.call_policy import hand_v1
from maj.environment import play
from maj.full_discard import CONTEXT_FEATURES, DECLARE_RIICHI, FULL_FEATURES, FURITEN, SHANTEN_LOSS, FullDiscard
from scripts.train_discard import save
from scripts.train_hand_reward import HandReturns


@lru_cache(maxsize=1)
def incumbent():
    return hand_v1()


class Diagnostics:
    def __init__(self, target, detailed=False):
        self.target = target
        self.detailed = detailed
        self.sums = dict(n=0, entropy=0., target_entropy=0., top2=0., concentrated=0,
                         retreat=0, tenpai_retreat=0, keep_tenpai_available=0, direct_discards=0)
        self.example = None

    def __call__(self, d, options, probabilities, chosen):
        totals = self.sums
        entropy = -sum(p * math.log(p) for p in probabilities if p > 0)
        top2 = sum(sorted(probabilities)[-2:])
        totals['n'] += 1
        totals['entropy'] += entropy
        totals['target_entropy'] += math.log(min(self.target, len(options)))
        totals['top2'] += top2
        totals['concentrated'] += top2 >= 0.8
        if not self.detailed:
            return
        i, features, _ = options[chosen]
        if features[DECLARE_RIICHI]:
            return  # A later decision will record the actual riichi discard.
        totals['direct_discards'] += 1
        hand = list(d.hand)
        hand.remove(d.legal[i].tile)
        distance = calculate_shanten(hand)
        best = distance - int(features[SHANTEN_LOSS])
        totals['keep_tenpai_available'] += best == 0
        if distance > best:
            totals['retreat'] += 1
            totals['tenpai_retreat'] += best == 0
            if self.example is None or self.example['best'] > best:
                moves = []
                for (index, f, _), prob in zip(options, probabilities):
                    label = 'riichi' if f[DECLARE_RIICHI] else tid_to_mjai(d.legal[index].tile)
                    moves.append(dict(move=label, p=prob, shanten=best+int(f[SHANTEN_LOSS]),
                                      copies=round(math.expm1(f[0])), furiten=bool(f[FURITEN])))
                self.example = dict(seat=d.seat, hand=[tid_to_mjai(t) for t in sorted(d.hand)],
                                    tile=tid_to_mjai(d.legal[i].tile), best=best,
                                    riichi=list(d.riichi), choices=moves)


class Learner(HandReturns, FullDiscard):
    """Accumulate per-hand gradients for the full-discard policy."""


def train_game(args):
    seed, seat, weights, temperature, target = args
    diag = Diagnostics(target)
    policy = Learner(weights, temperature, incumbent(), Random(800000 + seed), diag)
    agents = [incumbent()] * 4
    agents[seat] = policy
    result = play(seed, agents)
    policy.close_hand(result['scores'][seat])
    gradient = [0.] * len(weights)
    for reward, hand_gradient in policy.hands:
        advantage = reward + 0.25 * (2.5 - result['ranks'][seat])
        for k, g in enumerate(hand_gradient):
            gradient[k] += advantage * g
    return gradient, diag.sums


def checkpoint(weights, temperature, target, episodes):
    names = CONTEXT_FEATURES if len(weights) == len(CONTEXT_FEATURES) else FULL_FEATURES
    return dict(version=1, features=names, weights=weights.copy(),
                temperature=temperature, target=target, episodes=episodes)


def train(pool, cfg, out, initial):
    base = incumbent()
    cells = {}
    history = []
    for target in cfg['targets']:
        weights = initial.copy() if initial else [*base.weights, *cfg['extra_initial_weights']]
        temperature = cfg['initial_temperature']
        if 0 in cfg['checkpoints']:
            cells[f'k{target}-0'] = checkpoint(weights, temperature, target, 0)
        momentum = [0.] * len(weights)
        variance = momentum.copy()
        batch = cfg['batch']
        for start in range(0, cfg['episodes'], batch):
            jobs = [(cfg['train_seed']+i, i%4, weights, temperature, target)
                    for i in range(start, start+batch)]
            results = list(pool.map(train_game, jobs, chunksize=2))
            gradients, stats = zip(*results)
            n = sum(d['n'] for d in stats)
            entropy = sum(d['entropy'] for d in stats) / n
            goal = sum(d['target_entropy'] for d in stats) / n
            epoch = start // batch + 1
            for k, gs in enumerate(zip(*gradients)):
                g = mean(gs)
                momentum[k] = .9 * momentum[k] + .1 * g
                variance[k] = .999 * variance[k] + .001 * g*g
                weights[k] += cfg['learning_rate'] * momentum[k] / (1-.9**epoch) / (
                    math.sqrt(variance[k] / (1-.999**epoch)) + 1e-8)
            lower, upper = cfg['temperature_bounds']
            next_temperature = min(upper, max(lower, temperature * math.exp(cfg['temperature_gain']*(goal-entropy))))
            step = start+batch
            history.append(dict(target=target, episodes=step, temperature=temperature,
                                effective_choices=math.exp(entropy), decisions=n, weights=weights.copy()))
            temperature = next_temperature
            if step in cfg['checkpoints']:
                name = f'k{target}-{step}'
                cells[name] = checkpoint(weights, temperature, target, step)
                save(out/'checkpoints.json', cells)
                save(out/'training.json', history)
                print(name, 'T', round(temperature,3), flush=True)
    return cells


def evaluate_wall(args):
    seed, cells, detailed = args
    seats, observations, examples = {}, {}, {}
    control = play(seed, [incumbent()]*4)
    seats['base'] = [dict(rank=control['ranks'][s], points=control['scores'][s]) for s in range(4)]
    for name, c in cells.items():
        diag = Diagnostics(c['target'], detailed)
        rows = []
        for seat in range(4):
            agents = [incumbent()]*4
            agents[seat] = FullDiscard(c['weights'], c['temperature'], incumbent(), monitor=diag if detailed else None)
            result = play(seed, agents)
            rows.append(dict(rank=result['ranks'][seat], points=result['scores'][seat]))
        seats[name] = rows
        if detailed:
            observations[name] = diag.sums
            examples[name] = diag.example
    return dict(seed=seed, seats=seats, diagnostics=observations, examples=examples)


def report(rows, name):
    games = [g for row in rows for g in row['seats'][name]]
    return dict(rank=mean(g['rank'] for g in games), fourth=mean(g['rank']==4 for g in games),
                points=mean(g['points'] for g in games))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--expert-init', type=Path, help='expert.json from fit_expert_discards')
    mode.add_argument('--context', action='store_true', help='train finite incumbent and tenpai-quality features')
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use a fresh output directory')
    root = Path(__file__).resolve().parents[1]
    config = 'expert_retreat' if args.expert_init else 'context_retreat' if args.context else 'full_discard'
    cfg = json.loads((root/'configs'/(config+'.json')).read_text())
    initial = None
    if args.expert_init:
        expert = json.loads(args.expert_init.read_text())
        if tuple(expert['features']) != FULL_FEATURES or expert['temperature'] != cfg['initial_temperature']:
            parser.error('incompatible expert initialization')
        initial = expert['weights']
        save(out/'initial.json', expert)
    save(out/'config.json', cfg)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cells = train(pool, cfg, out, initial)
        dev = list(pool.map(evaluate_wall, ((cfg['development_seed']+i,cells,False)
                                            for i in range(cfg['development_blocks']))))
        save(out/'development.json', dev)
        fit = {name:report(dev,name) for name in cells}
        winner = min(cells, key=lambda n:(fit[n]['rank'], fit[n]['fourth'], cells[n]['episodes'], cells[n]['target']))
        print('Selected',winner,fit,flush=True)
        save(out/'policy.json',cells[winner])
        confirm = list(pool.map(evaluate_wall, ((cfg['confirmation_seed']+i,{winner:cells[winner]},True)
                                                for i in range(cfg['confirmation_blocks']))))
    save(out/'confirmation.json',confirm)
    diffs = [mean(a['rank']-b['rank'] for a,b in zip(row['seats'][winner],row['seats']['base'])) for row in confirm]
    gap = mean(diffs)
    critical = {192: 1.97246, 256: 1.96931, 384: 1.96618}[len(diffs)]
    half = critical * stdev(diffs)/math.sqrt(len(diffs))
    totals = {key:sum(r['diagnostics'][winner][key] for r in confirm) for key in confirm[0]['diagnostics'][winner]}
    n = totals['n']
    distribution = dict(effective_choices=math.exp(totals['entropy']/n), top2=totals['top2']/n,
                        fraction_top2_above_80=totals['concentrated']/n, counts=totals)
    result = dict(selected=winner, development=fit, candidate=report(confirm,winner), base=report(confirm,'base'),
                  delta=gap, ci95=[gap-half,gap+half], promote=gap+half<0, distribution=distribution)
    save(out/'summary.json',result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
