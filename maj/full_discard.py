"""Score every distinct legal discard, including a step back in shanten."""
from dataclasses import replace
import json
import math
from riichienv import ActionType as T, calculate_shanten
from .call_policy import CallPolicy, POLICIES, hand_v1
from .hand_value import declaration_pending, value_options
from .efficiency import FEATURES, discard_options, softmax

FULL_FEATURES = (*FEATURES, 'shanten_loss', 'late_shanten_loss', 'furiten_tenpai',
                 'missed_open_tanyao', 'declare_riichi')

CONTEXT_FEATURES = (*FULL_FEATURES, 'outside_incumbent_candidates', 'loss_beyond_incumbent',
                    'break_good_tenpai')

VALUE_FEATURES = (*CONTEXT_FEATURES, 'discard_flexibility_cost', 'conditional_win_value')
COMMITMENT_FEATURES = (*VALUE_FEATURES, 'late_furiten_declaration')
FEATURE_SETS = (FULL_FEATURES, CONTEXT_FEATURES, VALUE_FEATURES, COMMITMENT_FEATURES)

SHANTEN_LOSS = FULL_FEATURES.index('shanten_loss')
FURITEN = FULL_FEATURES.index('furiten_tenpai')
DECLARE_RIICHI = FULL_FEATURES.index('declare_riichi')


class FullDiscard(CallPolicy):
    def __init__(self, weights, temperature, base, rng=None, monitor=None):
        super().__init__(base.weights, base.tanyao, base.value_gain)
        if len(weights) not in tuple(map(len, FEATURE_SETS)) or not all(map(math.isfinite, weights)):
            raise ValueError('invalid full-discard weights')
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('invalid temperature')
        self.weights = tuple(weights)
        self.temperature = temperature
        self.rng = rng
        self.gradient = [0.] * len(weights)
        self.monitor = monitor

    @classmethod
    def load(cls, filename):
        data = json.loads((POLICIES / filename).read_text())
        if (data['version'] != 1 or tuple(data['features']) not in FEATURE_SETS
                or len(data['features']) != len(data['weights'])):
            raise ValueError('incompatible full-discard checkpoint')
        return cls(data['weights'], data['temperature'], hand_v1())

    def with_context(self, d, candidates, options):
        # The incumbent's yaku/defense filter supplies a finite feature. Keep
        # every legal candidate in the model's partition function.
        eligible = set(self.discard_candidates(replace(d, trace=None), candidates))
        base_loss = min(f[SHANTEN_LOSS] for i, f, _ in options if i in eligible)
        i, _, _ = next(o for o in options if o[1][8] == 0)
        hand = list(d.hand)
        hand.remove(d.legal[i].tile)
        good_tenpai = calculate_shanten(hand) == 0 and any(
            f[SHANTEN_LOSS] == 0 and not f[FURITEN] and round(math.expm1(f[0])) >= 3 for _, f, _ in options)
        return [(i, (*f, float(i not in eligible), max(0, f[SHANTEN_LOSS]-base_loss),
                     float(good_tenpai and f[SHANTEN_LOSS] > 0)), tie) for i, f, tie in options]

    def add_value(self, d, options, *, riichi, declaring, annotate=False):
        shape, value = self.weights[len(CONTEXT_FEATURES):len(VALUE_FEATURES)]
        options = value_options(d, options, SHANTEN_LOSS, riichi=riichi,
                                use_shape=bool(shape) or self.rng is not None,
                                use_value=bool(value) or self.rng is not None, annotate=annotate)
        if len(self.weights) == len(COMMITMENT_FEATURES):
            cost = (.5 + .5 * min(1., len(d.discards[d.seat]) / 18)) if declaring else 0.
            options = [(i, (*features, cost * features[FURITEN]), tie) for i, features, tie in options]
        return options

    def act(self, d):
        candidates = [i for i, a in enumerate(d.legal) if a.action_type == T.Discard]
        if not candidates or any(a.action_type in (T.Ron, T.Tsumo) for a in d.legal):
            return super().act(d)
        options = discard_options(d, candidates, allow_retreat=True)
        if len(self.weights) >= len(CONTEXT_FEATURES):
            options = self.with_context(d, candidates, options)
        context_options = options
        def score(features):
            return sum(w * x for w, x in zip(self.weights, features))
        if len(self.weights) >= len(VALUE_FEATURES):
            pending = declaration_pending(d)
            options = self.add_value(d, options, riichi=pending, declaring=pending and not d.riichi[d.seat],
                                     annotate=True)
        scores = [score(features) for _, features, _ in options]
        riichi = next((i for i, a in enumerate(d.legal) if a.action_type == T.Riichi), None)
        if riichi is not None:
            continuations = [o for o in context_options if o[1][SHANTEN_LOSS] == 0]
            if len(self.weights) >= len(VALUE_FEATURES):
                continuations = self.add_value(d, continuations, riichi=True, declaring=True)
            _, features, tie = max(continuations, key=lambda o: (score(o[1]), o[2]))
            declaration = list(features)
            declaration[DECLARE_RIICHI] = 1.
            options.append((riichi, tuple(declaration), tie))
            scores.append(score(features) + self.weights[DECLARE_RIICHI])
        if d.trace:
            d.trace.metric = 'Policy score'
            d.trace.detail = 'All legal discards compete. Training samples these shares. Live opponents play the highest score.'
            d.trace.scores.update((o[0], s) for o, s in zip(options, scores))
        chosen = self.choose(d, options, scores)
        if self.monitor is not None and len(options) > 1:
            self.monitor(d, options, softmax(scores, self.temperature), chosen)
        return options[chosen][0]
