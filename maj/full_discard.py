"""Score every distinct legal discard, including a step back in shanten."""
from dataclasses import replace
import json
import math
from riichienv import ActionType as T, calculate_shanten
from .call_policy import CallPolicy, POLICIES, hand_v1
from .ron_risk import trained_predictor
from .own_win import locked_wait_note, offense_options
from .hand_value import declaration_pending, value_options
from .efficiency import FEATURES, discard_options, softmax

FULL_FEATURES = (*FEATURES, 'shanten_loss', 'late_shanten_loss', 'furiten_tenpai',
                 'missed_open_tanyao', 'declare_riichi')

CONTEXT_FEATURES = (*FULL_FEATURES, 'outside_incumbent_candidates', 'loss_beyond_incumbent',
                    'break_good_tenpai')

VALUE_FEATURES = (*CONTEXT_FEATURES, 'discard_flexibility_cost', 'conditional_win_value')
COMMITMENT_FEATURES = (*VALUE_FEATURES, 'late_furiten_declaration')
RON_FEATURES = (*VALUE_FEATURES, 'immediate_ron_probability', 'ron_probability_far_from_tenpai')
OFFENSE_FEATURES = (*RON_FEATURES, 'expected_wait_payment', 'riichi_commitment', 'yaku_shape')
FEATURE_SETS = (FULL_FEATURES, CONTEXT_FEATURES, VALUE_FEATURES, COMMITMENT_FEATURES, RON_FEATURES, OFFENSE_FEATURES)

SHANTEN_LOSS = FULL_FEATURES.index('shanten_loss')
FURITEN = FULL_FEATURES.index('furiten_tenpai')
DECLARE_RIICHI = FULL_FEATURES.index('declare_riichi')


class FullDiscard(CallPolicy):
    declaration_head = None

    def __init__(self, weights, temperature, base, rng=None, monitor=None, *, ron_model=None):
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
        self.ron_model = ron_model
        self.late_furiten_risk = 0.
        if len(weights) >= len(RON_FEATURES) and ron_model is None:
            raise ValueError('ron-risk policy requires a fitted predictor')

    @classmethod
    def load(cls, filename):
        data = json.loads((POLICIES / filename).read_text())
        if (data['version'] != 1 or tuple(data['features']) not in FEATURE_SETS
                or len(data['features']) != len(data['weights'])):
            raise ValueError('incompatible full-discard checkpoint')
        predictor = trained_predictor(data['ron_model']) if tuple(data['features']) in (RON_FEATURES, OFFENSE_FEATURES) else None
        policy = cls(data['weights'], data['temperature'], hand_v1(), ron_model=predictor)
        policy.late_furiten_risk = data.get('late_furiten_risk',0.)
        if not 0 <= policy.late_furiten_risk <= 1:
            raise ValueError('invalid late furiten commitment risk')
        return policy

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

    def ron_inputs(self, d, options):
        kinds = {d.legal[i].tile // 4 for i, _, _ in options}
        chances = self.ron_model.predict(d, kinds)
        best = next(i for i, f, _ in options if f[SHANTEN_LOSS] == 0)
        hand = list(d.hand)
        hand.remove(d.legal[best].tile)
        far = calculate_shanten(hand) >= 2
        result = {}
        for i, _, _ in options:
            p = chances[d.legal[i].tile // 4]
            result[i] = (p, p if far else 0.)
            if d.trace:
                d.trace.ron_risk[i] = p
        return result

    def add_value(self, d, options, *, riichi, declaring, annotate=False, ron=None):
        shape, value = self.weights[len(CONTEXT_FEATURES):len(VALUE_FEATURES)]
        profiles = {} if len(self.weights) == len(OFFENSE_FEATURES) else None
        options = value_options(d, options, SHANTEN_LOSS, riichi=riichi,
                                use_shape=bool(shape) or self.rng is not None,
                                use_value=bool(value) or self.rng is not None or profiles is not None, annotate=annotate, profiles=profiles)
        if len(self.weights) == len(COMMITMENT_FEATURES):
            cost = (.5 + .5 * min(1., len(d.discards[d.seat]) / 18)) if declaring else 0.
            options = [(i, (*features, cost * features[FURITEN]), tie) for i, features, tie in options]
        if ron is not None:
            options = [(i, (*features, *ron[i]), tie) for i, features, tie in options]
        if profiles is not None:
            options = offense_options(d,options,profiles,riichi,declaring,bool(self.weights[-1]),annotate)
        return options

    def act(self, d):
        candidates = [i for i, a in enumerate(d.legal) if a.action_type == T.Discard]
        if not candidates:
            return super().act(d)
        if any(a.action_type in (T.Ron, T.Tsumo) for a in d.legal):
            if d.trace and self.ron_model is not None:
                kinds = {d.legal[i].tile // 4 for i in candidates}
                risk = self.ron_model.predict(d, kinds)
                d.trace.ron_risk.update((i, risk[d.legal[i].tile // 4]) for i in candidates)
            return super().act(d)
        options = discard_options(d, candidates, allow_retreat=True)
        if len(self.weights) >= len(CONTEXT_FEATURES):
            options = self.with_context(d, candidates, options)
        context_options = options
        ron = self.ron_inputs(d, options) if self.ron_model is not None else None
        def score(features):
            return sum(w * x for w, x in zip(self.weights, features))
        if len(self.weights) >= len(VALUE_FEATURES):
            pending = declaration_pending(d)
            options = self.add_value(d, options, riichi=pending, declaring=pending and not d.riichi[d.seat],
                                     annotate=True, ron=ron)
        scores = [score(features) for _, features, _ in options]
        riichi = next((i for i, a in enumerate(d.legal) if a.action_type == T.Riichi), None)
        if riichi is not None:
            continuations = [o for o in context_options if o[1][SHANTEN_LOSS] == 0]
            if len(self.weights) >= len(VALUE_FEATURES):
                continuations = self.add_value(d, continuations, riichi=True, declaring=True, ron=ron)
            riichi_cut, features, tie = max(continuations, key=lambda o: (score(o[1]), o[2]))
            extra_risk = (self.late_furiten_risk if len(d.discards[d.seat]) >= 8
                          and all(f[FURITEN] for _, f, _ in continuations) else 0.)
            if len(self.weights) == len(OFFENSE_FEATURES) and d.trace:
                d.trace.notes[riichi] = locked_wait_note(d,riichi_cut)
                if extra_risk:
                    d.trace.notes[riichi] += ' · higher future deal-in risk after locking this furiten wait'
            declaration = list(features)
            declaration[DECLARE_RIICHI] = 1.
            if extra_risk:
                declaration[len(VALUE_FEATURES)] += extra_risk
            options.append((riichi, tuple(declaration), tie))
            reach_score = score(features) + self.weights[DECLARE_RIICHI]
            if extra_risk:
                reach_score += self.weights[len(VALUE_FEATURES)] * extra_risk
            if self.declaration_head is not None:
                quiet = max(range(len(scores)), key=lambda j: (scores[j], options[j][2]))
                quiet_index, quiet_features, _ = options[quiet]
                if quiet_features[SHANTEN_LOSS] == 0:
                    reach_score = self.declaration_head(
                        d, riichi, riichi_cut, quiet_index, scores[quiet], reach_score, self.temperature
                    )
            scores.append(reach_score)
        if d.trace:
            d.trace.metric = 'Policy score'
            d.trace.detail = 'All legal discards compete. Training samples these shares. Live opponents play the highest score.'
            d.trace.scores.update((o[0], s) for o, s in zip(options, scores))
        chosen = self.choose(d, options, scores)
        if self.monitor is not None and len(options) > 1:
            self.monitor(d, options, softmax(scores, self.temperature), chosen)
        return options[chosen][0]
