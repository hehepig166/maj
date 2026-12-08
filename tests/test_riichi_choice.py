import unittest
from dataclasses import replace

from maj.environment import PolicyTrace
from maj.riichi_choice import AXES, BIN_NAMES, FEATURES, PAIRS, RiichiHead, expand, feature_row
from tests.test_hand_value import position


class RiichiChoiceTests(unittest.TestCase):
    def row(self, d, cut):
        values = feature_row(d, cut, cut)
        self.assertEqual(len(values), len(FEATURES))
        return dict(zip(FEATURES, values))

    def test_shape_and_dama_yaku_are_distinct(self):
        d, cut, _ = position('123m46p123678s11z')
        r = self.row(d, cut)
        self.assertEqual(r['live_copies'], 4)
        self.assertEqual(r['dama_ron_k'], 0)
        self.assertGreater(r['extra_ron_k'], 0)
        self.assertGreater(r['upgrade_draw_share'], 0)
        self.assertLessEqual(r['upgrade_draw_share'], 1)
        rich, tile, _ = position('123456789m23p55s')
        self.assertGreater(self.row(rich, tile)['dama_ron_k'], 0)

    def test_threat_furiten_and_deposit_use_visible_state(self):
        d, cut, _ = position('123m46p123678s11z')
        d = replace(d, discards=((53,),(),(),()), riichi=(False,True,False,False),
                    scores=(31000,30700,20800,17500), round_wind=1, hand_index=3)
        r = self.row(d, cut)
        self.assertEqual(r['furiten'], 1)
        self.assertEqual(r['live_copies'], 3)
        self.assertEqual(r['riichi_opponents'], 1)
        self.assertEqual(r['late_leader'], 1)
        self.assertEqual(r['stick_costs_rank'], 1)
        self.assertEqual(r['extra_ron_k'], 0)
        self.assertEqual(r, self.row(replace(d, events=('unrelated event',)), cut))

    def test_schema_and_score_alignment(self):
        from types import SimpleNamespace
        d, cut, _ = position('123m46p123678s11z')
        trace = PolicyTrace(notes={0:'Reach',1:'Discard'})
        d = replace(d, legal=(SimpleNamespace(tile=None), SimpleNamespace(tile=cut)), trace=trace)
        model = dict(version=1, features=FEATURES, bias=-1.5, margin=0., weights=[0.]*len(FEATURES))
        head = RiichiHead.load(model)
        self.assertEqual(head(d, 0, 1, 1, 3., 5., .2), 2.7)
        self.assertIn('vs dama', trace.notes[0])
        self.assertIn('vs dama', trace.notes[1])
        with self.assertRaises(ValueError):
            RiichiHead.load(dict(model, weights=[float('nan')]*len(FEATURES)))

    def test_nonlinear_bins_are_sparse_and_thresholds_keep_b0_scores(self):
        from types import SimpleNamespace
        d, cut, _ = position('123m46p123678s11z')
        row = feature_row(d, cut, cut)
        expanded = expand(row)
        self.assertEqual(sum(expanded[len(row):]), len(AXES)+len(PAIRS))
        self.assertEqual(len(expanded), len(FEATURES)+len(BIN_NAMES))
        self.assertEqual(len(set(BIN_NAMES)), len(BIN_NAMES))
        weights = [0.]*len(expanded)
        width_idx = len(FEATURES) + BIN_NAMES.index("width_bin_3")
        weights[width_idx] = .2
        params = dict(version=2, features=(*FEATURES, *BIN_NAMES), bias=0.,
                      weights=weights, margin=0., deadband=.25)
        head = RiichiHead.load(params)
        self.assertAlmostEqual(head.advantage(row), .2)
        d = replace(d, legal=(SimpleNamespace(tile=None), SimpleNamespace(tile=cut)))
        self.assertEqual(head(d,0,1,1,1.,.5,.1), .5)
        force = RiichiHead.load(dict(params, deadband=.1))
        self.assertAlmostEqual(force(d,0,1,1,1.,.5,.1), 1.02)
        with self.assertRaises(ValueError):
            RiichiHead.load(dict(params, deadband=-.01))

    def test_selectable_checkpoint_survives_table_save(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from maj.call_policy import MATCH_POLICIES
        from maj.table import Table
        name = 'situational-riichi'
        agent = MATCH_POLICIES[name]()
        self.assertIsInstance(agent.declaration_head, RiichiHead)
        self.assertIsNone(MATCH_POLICIES['rl-b0']().declaration_head)
        table = Table(42, name)
        with TemporaryDirectory() as tmp:
            save = Path(tmp)/'table.json'
            table.save(save)
            restored = Table.load(save)
        self.assertEqual(restored.state()['policy'], name)
        self.assertEqual(restored.state()['hint'], table.state()['hint'])
