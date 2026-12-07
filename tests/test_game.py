import json
import unittest
from riichienv import GameRule, HandEvaluator, parse_hand, calculate_shanten
from maj.agents import DrawDiscard, Shanten
from maj.environment import engine, observe, play


class RulesTests(unittest.TestCase):
    def test_start_and_visibility(self):
        game = engine()
        obs = game.reset(seed=9)[0]
        d = observe(obs)
        self.assertEqual(d.scores, (25000,) * 4)
        self.assertEqual(game.ranks(), [1, 2, 3, 4])
        self.assertEqual(len(d.hand), 14)
        start = next(e for s in d.events if (e := json.loads(s))['type'] == 'start_kyoku')
        self.assertEqual(start['tehais'][1:], [['?'] * 13] * 3)

    def test_platform_switches(self):
        rule = GameRule.default_mjsoul()
        self.assertFalse(rule.sanchaho_is_draw)
        for flag in ('kuikae_forbidden', 'is_daisuushii_double', 'is_suuankou_tanki_double',
                     'is_junsei_chuurenpoutou_double', 'is_kokushi_musou_13machi_double',
                     'yakuman_pao_is_liability_only', 'allows_ron_on_ankan_for_kokushi_musou'):
            self.assertTrue(getattr(rule, flag), flag)

    def test_tenpai(self):
        tiles, melds = parse_hand('123m456p789s1112z')
        self.assertEqual(calculate_shanten(tiles), 0)
        self.assertEqual(HandEvaluator(tiles, melds).get_waits(), [28])

    def test_invalid_agent(self):
        class Invalid:
            def act(self, d):
                return -1
        with self.assertRaisesRegex(ValueError, "Illegal action"):
            play(2, [Invalid()] * 4)

    def test_full_match(self):
        row = play(3, [Shanten(), DrawDiscard(), Shanten(), DrawDiscard()])
        self.assertEqual(sum(row['scores']), 100000)
        self.assertEqual(sorted(row['ranks']), [1, 2, 3, 4])

    def test_west_extension_and_cap(self):
        game = engine(17)
        pending = game.reset(seed=17)
        policy = DrawDiscard()
        while not game.done():
            actions = {}
            for seat, raw in pending.items():
                d = observe(raw)
                for event in map(json.loads, d.events):
                    if event['type'] == 'tsumo' and event['actor'] != seat:
                        self.assertIn(event.get('pai'), ('?', None))
                actions[seat] = d.legal[policy.act(d)]
            pending = game.step(actions)
        rounds = [(e['bakaze'], e['kyoku']) for e in game.mjai_log if e['type'] == 'start_kyoku']
        self.assertEqual(rounds, [(w, n) for w in ('E', 'S', 'W') for n in range(1, 5)])
        self.assertEqual(game.scores(), [25000] * 4)

    def test_repeatability(self):
        def run():
            return play(71, [Shanten() for _ in range(4)])
        self.assertEqual(run(), run())
