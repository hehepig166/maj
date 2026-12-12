"""Run the hosted policy in a four-player RiichiLab validation or ranked game."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from maj.environment import engine
from maj.call_policy import MATCH_POLICIES
from maj.riichilab import ArenaSeat, matches

DEFAULT_TOKEN = Path.home()/'.config/maj/riichilab.token'


async def run(mode, token, output, policy):
    from websockets.asyncio.client import connect

    bot = ArenaSeat(MATCH_POLICIES[policy]())
    endpoint = 'wss://game.riichi.dev/ws/'+mode
    result = dict(mode=mode, policy=policy)
    ended = False
    worst = 0.
    async with connect(endpoint, additional_headers={'Authorization': 'Bearer '+token},
                       max_size=4*1024*1024) as ws:
        print('Connected to', mode, flush=True)
        async for raw in ws:
            if not isinstance(raw,str):
                continue
            msg = json.loads(raw)
            kind = msg.get('type')
            if 'error' in msg:
                raise RuntimeError(str(msg['error']))
            bot.event(msg)
            if kind == 'request_action':
                now = monotonic()
                answer = bot.respond(msg)
                await ws.send(json.dumps(answer))
                worst = max(worst, monotonic()-now)
            elif kind == 'start_game':
                result['seat'] = bot.seat
                print('Started game at seat',bot.seat,flush=True)
            if kind in ('start_game','start_kyoku','reach_accepted','hora','ryukyoku','end_kyoku',
                        'end_game','validation_result') or kind=='action_ack' and msg['status']!='accepted':
                output.write(json.dumps(msg)+'\n')
                output.flush()
            if kind == 'end_game':
                ended = True
                result['scores'] = msg.get('scores')
                if mode == 'ranked':
                    break
            if kind == 'validation_result':
                result['passed'] = msg.get('passed') is True
                break
    result.update(ended=ended,requests=bot.requests,acks=dict(bot.acks),max_inference_ms=round(1000*worst,1))
    output.write(json.dumps(dict(type='client_result',**result))+'\n')
    print(json.dumps(result),flush=True)
    if (mode=='validate' and not result.get('passed')) or (mode=='ranked' and not ended):
        raise RuntimeError('Game closed before successful completion')


def local_check(policy, seed):
    """Exercise serialized observations and response matching without arena credentials."""
    game = engine(seed)
    pending = game.reset(seed=seed)
    clients = [ArenaSeat(MATCH_POLICIES[policy]()) for _ in range(4)]
    for seat, client in enumerate(clients):
        client.event(dict(type='start_game', id=seat))
    offset = requests = 0
    while not game.done():
        events = game.mjai_log
        for event in events[offset:]:
            if event['type'] != 'start_game':
                for client in clients:
                    client.event(event)
        offset = len(events)
        moves = {}
        for seat, obs in pending.items():
            actions = obs.legal_actions()
            menu = [json.loads(action.to_mjai()) for action in actions]
            request = dict(request_id=requests, observation=obs.serialize_to_base64(),
                           possible_actions=menu)
            reply = clients[seat].respond(request)
            if reply.get('request_id') != requests:
                raise ValueError('Reply has the wrong request ID')
            # Recover a legal native action from the reply, including draw/held identity.
            native = next((action for action, item in zip(actions, menu)
                           if matches(reply, item) and (
                               reply['type'] != 'dahai' or
                               reply['tsumogiri'] == (action.tile == obs.drawn_tile))), None)
            if native is None:
                raise ValueError(f'Cannot apply reply to local engine: {reply}')
            moves[seat] = native
            requests += 1
        pending = game.step(moves)
    return dict(mode='local', policy=policy, seed=seed, requests=requests,
                scores=game.scores(), ranks=game.ranks())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('local','validate','ranked'))
    p.add_argument('--token-file',type=Path,default=DEFAULT_TOKEN)
    limit = p.add_mutually_exclusive_group()
    limit.add_argument('--games', type=int, default=1)
    limit.add_argument('--hours', type=int, help='Queue ranked games for this many hours, finishing the last one.')
    p.add_argument('--policy',choices=MATCH_POLICIES,default='situational-riichi')
    p.add_argument('--output',type=Path,help='New game logs are created exclusively here.')
    p.add_argument('--seed',type=int,default=42,help='First seed for offline checks.')
    p.add_argument('--stop-file',type=Path,help='Check this path before starting each online game.')
    a=p.parse_args()
    if a.hours is not None and (a.hours < 1 or a.mode != 'ranked'):
        p.error('--hours requires ranked mode and a positive number of hours.')
    if a.games<1 or (a.mode=='validate' and a.games!=1):
        p.error('Specify one validation game or a positive ranked game count.')
    if a.mode=='local':
        for i in range(a.games):
            print(json.dumps(local_check(a.policy,a.seed+i)),flush=True)
        return
    if a.output is None and a.hours is None:
        p.error('Online games require --output.')
    token=(os.environ.get('RIICHILAB_TOKEN') or a.token_file.read_text()).strip()
    if not token or any(ch.isspace() for ch in token):
        p.error('Expected one bot token.')
    if a.output is None:
        root = Path('data/local')
        root.mkdir(parents=True, exist_ok=True)
        a.output = Path(mkdtemp(prefix=f'riichilab-{a.policy}-', dir=root))
    a.output.mkdir(parents=True, exist_ok=True)
    print(f'Game logs: {a.output.resolve()}', flush=True)
    deadline = monotonic() + a.hours * 3600 if a.hours else None
    i = 0
    while deadline is not None or i < a.games:
        if deadline is not None and monotonic() >= deadline:
            print('Time limit reached. Ranked session finished.', flush=True)
            break
        i += 1
        if a.stop_file is not None and a.stop_file.exists():
            print('Stop file found. Ranked or validation session finished.',flush=True)
            break
        with (a.output/f'{a.mode}-{i:04}.jsonl').open('x') as fp:
            asyncio.run(run(a.mode,token,fp,a.policy))


if __name__=='__main__':
    main()
