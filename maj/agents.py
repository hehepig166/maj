from riichienv import ActionType as T, calculate_shanten

from .environment import Decision


class DrawDiscard:
    """Accept wins and riichi, stay closed, otherwise discard the draw."""

    def discard(self, d, candidates):
        if d.trace:
            d.trace.detail = 'Prefer discarding the drawn tile.'
        return min(candidates, key=lambda i: (d.legal[i].tile != d.drawn_tile, i))

    def act(self, d: Decision) -> int:
        for kind in (T.Ron, T.Tsumo, T.Riichi):
            for i, action in enumerate(d.legal):
                if action.action_type == kind:
                    if d.trace:
                        d.trace.detail = 'Take a win when available, then prioritize riichi.'
                    return i
        discards = [i for i, action in enumerate(d.legal) if action.action_type == T.Discard]
        if discards:
            return self.discard(d, discards)
        if d.trace:
            d.trace.detail = 'Pass when no call meets the policy rules.'
        return next(i for i, action in enumerate(d.legal) if action.action_type == T.Pass)


class Shanten(DrawDiscard):
    """Minimize distance to tenpai, preserve red fives, then discard the draw."""

    def discard(self, d, candidates):
        def cost(i):
            tile = d.legal[i].tile
            remaining = list(d.hand)
            remaining.remove(tile)
            distance = calculate_shanten(remaining)
            if d.trace:
                d.trace.metric = 'Shanten'
                d.trace.detail = 'Lower shanten ranks first, then preserve red fives and prefer the drawn tile.'
                d.trace.scores[i] = distance
            return distance, tile in (16, 52, 88), tile != d.drawn_tile, i

        return min(candidates, key=cost)
