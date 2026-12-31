# Did the change help? Causal methods, explained

This note goes with `pipeline/evaluate_causal.py`. The question: a store changed its policy. How much of the
change in its sales came from the policy, and how much would have happened anyway?

Sales change for many reasons: growth, seasons, the economy, a new competitor. A simple comparison before and
after mixes all of them. The methods below differ in what they assume about those other reasons.

## The setting

- One **treated** store changes its policy at week `T`. Here it is a fast-growing store, as pilots usually are.
- Twenty **control** stores keep the old policy throughout.
- Outcome `y` is weekly units. We want the average effect of the change on the treated store after `T`.

In the simulation the true effect is **+10%**. So a good method should land near 10%.

## 1. Before and after (naive)

Compare the treated store's sales after `T` with its sales before `T`.

    effect = mean(y_treated, after) / mean(y_treated, before) - 1

**Assumes:** nothing else changed between the two periods.
**Breaks when:** the store was on a trend. A fast-growing pilot looks like it "improved" even without the change.
**Result here:** **+3.1%**, far below the true +10%. The growth of the pilot hid part of the effect.

## 2. Difference in differences (DiD)

Compare the change in the treated store with the change in the control stores over the same weeks.

    effect = (mean(y_treated, after) - mean(y_treated, before))
           - (mean(y_control, after) - mean(y_control, before))

**Assumes parallel trends:** without the change, the treated store would have moved the same way as the controls.
The controls remove the seasons and the economy, which move everyone.
**Breaks when:** the treated store has its own trend that the controls do not share. Our pilot grows faster,
so DiD over-corrects here.
**Result here:** **+13.8%**, above the true +10%. The pilot grew faster than the controls, so part of its growth
was wrongly credited to the change.

## 3. Synthetic control

Build a stand-in for the treated store as a weighted mix of the control stores, fitted on the weeks before `T`.
After `T`, the gap between the store and its stand-in is the effect.

1. Choose weights `w` for the controls so that the mix matches the treated store before `T`:

       minimise  sum over pre-weeks ( y_treated(t) - sum_j w_j * y_j(t) )^2
       subject to  w_j >= 0  and  sum_j w_j = 1

   The code solves this with non-negative least squares, with an extra penalty to keep the weights summing to one.
2. After `T`, the synthetic store is `sum_j w_j * y_j(t)`.
3. The effect is the treated store's sales minus its synthetic twin, in percent.

**Assumes:** a weighted mix of the controls could have followed the treated store's path, had nothing changed.
The fit before `T` is the evidence for this. The method cannot correct for a shock that hits only the treated
store after `T`.
**Breaks when:** the pre-period is short, or no mix of controls can match the treated store (it is too unusual).
**Result here:** **+11.9%**, close to the true +10%.

## Which to use

| Situation | Method |
|---|---|
| Many stores, you can choose who gets the change | A/B test with stores as the unit (see the page) |
| One or a few stores or regions changed, and you can not randomise | Synthetic control |
| Few stores, long history, controls track the treated one | Difference in differences, with a parallel-trends check |
| Quick look only | Before and after, and say it is not causal |

**Checks to run with any of them:**
- Placebo tests: pretend the change happened in a control store or before `T`. The "effect" there should be near zero.
- Pre-period fit: the treated store and its synthetic twin should track each other before `T`. If they do not, do not trust the result.
- Report the spread, not only the point estimate: the simulation runs many chains to see how much the answer moves.

## Uplift models and randomised tests

Synthetic control and DiD answer "what did the change do on average?". An **uplift model** answers "who reacts?":
it predicts the effect for each user or product from their features. It needs a randomised test to learn from,
because only a random split shows what would have happened without the treatment. Without that, an uplift model
learns who was treated, not who responds.

## Where it lives

- Code: `pipeline/evaluate_causal.py` (the three estimators and the simulation).
- Results: `docs/causal_results.json`.
- Run: `python -m pipeline.evaluate_causal`.
