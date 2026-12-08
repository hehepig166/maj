"""Relative-seat, player-visible inputs for the wait-choice experiments."""
from .efficiency import RED

KINDS = 34
# First four hand/draw/indicator planes, ten per seat, then two red flags.
CHANNELS = 46
SCALARS = 18


def encode(decision):
    d = decision
    planes = [[0.] * KINDS for _ in range(CHANNELS)]
    for tile in d.hand:
        planes[0][tile // 4] += .25
        if tile in RED:
            planes[1][tile // 4] = 1.
    if d.drawn_tile is not None:
        planes[2][d.drawn_tile // 4] = 1.
        if d.drawn_tile in RED:
            planes[44][d.drawn_tile // 4] = 1.
    for tile in d.indicators:
        planes[3][tile // 4] += .25
        if tile in RED:
            planes[45][tile // 4] = 1.
    scalars = []
    for relative in range(4):
        seat = (d.seat + relative) % 4
        start = 4 + 10 * relative
        occurrence = [0] * KINDS
        for turn, tile in enumerate(d.discards[seat], 1):
            k = tile // 4
            planes[start][k] += .25
            if tile in RED:
                planes[start + 1][k] = 1.
            planes[start + 2 + occurrence[k]][k] = turn / 24.
            occurrence[k] += 1
        for meld in d.public_melds[seat]:
            is_sequence = len({tile // 4 for tile in meld}) > 1
            for tile in meld:
                k = tile // 4
                planes[start + 6][k] += .25
                if tile in RED:
                    planes[start + 7][k] = 1.
                if is_sequence:
                    planes[start + 8][k] += .25
                if len(meld) == 4:
                    planes[start + 9][k] = 1.
        scalars.extend((d.scores[seat]/30000., float(d.riichi[seat]), float(seat == d.dealer)))
    scalars.extend((d.round_wind/3., d.hand_index/3., d.honba/8., d.sticks/8.,
                    len(d.discards[d.seat])/24., float(d.passed_ron_after_riichi)))
    return planes, scalars
