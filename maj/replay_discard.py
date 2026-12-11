"""Reconstruct equivalent physical copies in MJAI replay discard observations."""

from collections import defaultdict
from dataclasses import replace

from riichienv import Action, ActionType, Meld
from riichienv.convert import mjai_to_tid
from .efficiency import RED


def public_discards(events):
    """Take dora only from announcements preceding the observed discard."""
    hands = []
    for event in events:
        kind = event["type"]
        if kind == "start_kyoku":
            hands.append([])
            indicators = [mjai_to_tid(event["dora_marker"])]
            declaring = None
            forbidden = set()
        elif kind in ("chi", "pon"):
            face = mjai_to_tid(event["pai"]) // 4
            forbidden = {face}
            if kind == "chi":
                others = sorted(mjai_to_tid(t) // 4 for t in event["consumed"])
                if face < others[0] and face % 9 < 6:
                    forbidden.add(face + 3)
                elif face > others[-1] and face % 9 >= 3:
                    forbidden.add(face - 3)
        elif kind == "dora":
            indicators.append(mjai_to_tid(event["dora_marker"]))
        elif kind == "reach":
            declaring = event["actor"]
        elif kind == "dahai":
            hands[-1].append(
                (
                    event["actor"],
                    mjai_to_tid(event["pai"]),
                    tuple(indicators),
                    declaring == event["actor"],
                    frozenset(forbidden),
                )
            )
            forbidden = set()
            declaring = None
    return hands


def restore_copies(decision, melds, markers, forbidden):
    """Preserve red fives, the drawn copy and called-tile overlap with the river.

    MJAI identifies faces, so equal ordinary copies within a zone are interchangeable.
    Native turn menus put the drawn tile after the sorted concealed hand.
    """
    used = set()

    def allocate(face):
        start = 4 * (face // 4)
        for tile in range(start, start + 4):
            if tile not in used and (tile in RED) == (face in RED):
                used.add(tile)
                return tile
        raise ValueError(f"Replay shows too many copies of tile {face}")

    hand = [allocate(t) for t in decision.hand]
    drawn = None
    if decision.drawn_tile is not None:
        matching = [
            t
            for t in hand
            if t // 4 == decision.drawn_tile // 4
            and (t in RED) == (decision.drawn_tile in RED)
        ]
        drawn = matching[-1]
        hand.remove(drawn)
    hand.sort()
    if drawn is not None:
        hand.append(drawn)
    indicators = tuple(allocate(t) for t in markers)
    rivers = tuple(tuple(allocate(t) for t in river) for river in decision.discards)
    available = defaultdict(list)
    for river in rivers:
        for tile in river:
            available[(tile // 4, tile in RED)].append(tile)
    rebuilt = []
    for group in melds:
        player = []
        for meld in group:
            faces = list(meld.tiles)
            called = None
            if meld.opened:
                face = meld.called_tile
                called = available[(face // 4, face in RED)].pop()
                faces.remove(face)
            tiles = [allocate(t) for t in faces]
            if called is not None:
                tiles.append(called)
            player.append(
                Meld(meld.meld_type, sorted(tiles), meld.opened, meld.from_who, called)
            )
        rebuilt.append(player)
    public = tuple(tuple(tuple(m.tiles) for m in group) for group in rebuilt)
    legal_faces = {(a.tile // 4, a.tile in RED) for a in decision.legal}
    legal = tuple(
        Action(ActionType.Discard, tile=t, actor=decision.seat)
        for t in hand
        if t // 4 not in forbidden and (t // 4, t in RED) in legal_faces
    )
    return replace(
        decision,
        hand=tuple(hand),
        drawn_tile=drawn,
        legal=legal,
        indicators=indicators,
        discards=rivers,
        public_melds=public,
        own_melds=public[decision.seat],
        hand_melds=tuple(rebuilt[decision.seat]),
        meld_tiles=tuple(t for group in public for meld in group for t in meld),
    )
