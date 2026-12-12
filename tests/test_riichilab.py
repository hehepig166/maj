import json
import unittest

from maj.call_policy import MATCH_POLICIES
from maj.environment import DiscardHistory, engine, observe
from maj.riichilab import ArenaSeat, matches


class RiichiLabTests(unittest.TestCase):
    def test_wire_identity(self):
        chi = dict(type='chi', actor=1, target=0, pai='4p', consumed=['5pr','6p'])
        self.assertTrue(matches(chi,dict(chi,consumed=['6p','5pr'])))
        self.assertFalse(matches(chi,dict(chi,consumed=['5p','6p'])))
        self.assertFalse(matches(chi,dict(chi,target=2)))
        draw = dict(type='dahai',pai='4p',tsumogiri=True)
        self.assertFalse(matches(draw,dict(draw,tsumogiri=False)))
        self.assertTrue(matches(draw,dict(type='dahai',pai='4p')))

    def test_complete_wire_match_agrees_with_native_policy(self):
        policy = MATCH_POLICIES['situational-riichi']()
        game = engine(42)
        pending = game.reset(seed=42)
        clients = [ArenaSeat(policy) for _ in range(4)]
        for seat, client in enumerate(clients):
            client.event(dict(type='start_game',id=seat))
        history, offset, steps = DiscardHistory(), 0, 0
        while not game.done():
            events = game.mjai_log
            for event in events[offset:]:
                if event['type'] != 'start_game':
                    for client in clients:
                        client.event(event)
            offset = len(events)
            moves = {}
            for seat, obs in pending.items():
                d = observe(obs,history=history)
                self.assertEqual(tuple(clients[seat].passed), d.passed_since_riichi)
                expected = d.legal[policy.act(d)]
                request = dict(request_id=steps,observation=obs.serialize_to_base64(),
                               possible_actions=[json.loads(a.to_mjai()) for a in d.legal])
                reply = clients[seat].respond(request)
                self.assertEqual(reply['request_id'],steps)
                for k,v in json.loads(expected.to_mjai()).items():
                    self.assertEqual(reply[k],v)
                if reply['type']=='dahai':
                    self.assertEqual(reply['tsumogiri'],expected.tile==d.drawn_tile)
                moves[seat] = expected
                steps += 1
            history.record(pending,moves)
            pending = game.step(moves)
        self.assertGreater(steps,100)

    def test_announced_extra_fields(self):
        self.assertTrue(matches(dict(type='hora',actor=0),dict(type='hora',actor=0,target=3)))
        self.assertTrue(matches(dict(type='ryukyoku'),dict(type='ryukyoku',reason='kyushu_kyuhai')))

    def test_local_mode_uses_selected_registry_model(self):
        from scripts.riichilab import local_check
        result = local_check('rl-b0', 45)
        self.assertEqual(result['policy'], 'rl-b0')
        self.assertGreater(result['requests'], 100)
        self.assertEqual(sorted(result['ranks']), [1, 2, 3, 4])

    def test_ranked_deadline_allows_already_queued_game_to_finish(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import AsyncMock, patch
        from scripts import riichilab

        with TemporaryDirectory() as folder:
            args = ['riichilab', 'ranked', '--policy', 'push-balanced',
                    '--hours', '24', '--output', folder]
            with patch('sys.argv', args), patch.dict('os.environ', RIICHILAB_TOKEN='offline'), \
                    patch.object(riichilab, 'monotonic', side_effect=[0, 0, 86399, 86400]), \
                    patch.object(riichilab, 'run', new_callable=AsyncMock) as game:
                riichilab.main()
            self.assertEqual(game.await_count, 2)
            self.assertEqual(game.await_args.args[3], 'push-balanced')
