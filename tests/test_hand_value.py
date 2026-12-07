import unittest
from dataclasses import replace

from riichienv import parse_hand
from maj.environment import engine, observe
from maj.hand_value import adjacent_copies, declaration_pending, wait_payments


def position(text, *, riichi=False):
    hand, melds = parse_hand(text)
    cut = 135 if 135 not in hand and all(135 not in m.tiles for m in melds) else 123
    d = replace(observe(engine(0).reset(seed=0)[0]), hand=tuple([*hand, cut]),
                hand_melds=tuple(melds), seat=0, dealer=0, indicators=(),
                meld_tiles=tuple(t for m in melds for t in m.tiles),
                own_melds=tuple(tuple(m.tiles) for m in melds),
                discards=((), (), (), ()), riichi=(riichi, False, False, False))
    return d, cut, set(d.hand).union(d.meld_tiles)


class HandValueTests(unittest.TestCase):
    def test_unseen_red_copy_and_real_yaku_determine_ron(self):
        d, cut, known = position('123m46p123678s11z')
        ron, tsumo = wait_payments(d, cut, known, False)
        self.assertEqual(ron, 0.)
        self.assertGreater(tsumo, 0.)
        ron, tsumo = wait_payments(d, cut, known, True)
        only_plain = wait_payments(d, cut, known | {52}, True)
        only_red = wait_payments(d, cut, known | {53,54,55}, True)
        self.assertGreater(only_red[0], only_plain[0])
        self.assertEqual(ron, (3*only_plain[0]+only_red[0])/4)
        self.assertEqual(tsumo, (3*only_plain[1]+only_red[1])/4)
        self.assertEqual(wait_payments(d, cut, known | {52,53,54,55}, True), (0.,0.))

    def test_open_value_honor_and_closed_kan(self):
        d, cut, known = position('234m46p678s11z(p555z)')
        self.assertGreater(wait_payments(d, cut, known, False)[0], 0.)
        d, cut, known = position('45m123p456s11z(k7777z)')
        clean = wait_payments(d, cut, known, False)
        self.assertGreater(clean[0], 0.)
        river = ((8,), (), (), ())
        barred = wait_payments(replace(d, discards=river), cut, known | {8}, False)
        # The 3m in our river bars ron on 6m as well. Check total tsumo on the same copies.
        self.assertEqual(barred[0], 0.)
        self.assertEqual(barred[1], wait_payments(d, cut, known | {8}, False)[1])

    def test_declaration_transition_and_suit_boundaries(self):
        d, _, _ = position('123m46p123678s11z')
        self.assertTrue(declaration_pending(replace(d, events=('{"actor":0,"type":"reach"}',))))
        self.assertFalse(declaration_pending(replace(d, events=('{"actor":1,"type":"reach"}',))))
        self.assertEqual(adjacent_copies(8,[4]*34),8)
        self.assertEqual(adjacent_copies(27,[4]*34),0)
