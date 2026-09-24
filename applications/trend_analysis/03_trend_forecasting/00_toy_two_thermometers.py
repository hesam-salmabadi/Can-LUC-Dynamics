"""The joint trend model on six numbers, with every step shown as arithmetic.

03_state_space_trend.py hands the same problem to a sampler, which explores all
the unknowns at once and returns a posterior. That is the right way to do it and
the wrong way to understand it, because nothing intermediate is ever visible.

Here the same logic runs on two three-day thermometer series, small enough that
the offset and the noise scales can be worked out by hand and checked. Run it
and read the output beside the code.

THE SETUP
    Two thermometers in one room. The true temperature is never observed. It
    happens to be 19, 20, 21 -- rising one degree a day -- but the estimator is
    never told this, and nothing below uses it except the final line, to check.

        day             1     2     3      slope fitted alone
        thermometer A   21    22    23     +1.0 /day
        thermometer B   15    20    19     +2.0 /day

    A reads two degrees high but is steady. B reads two degrees low and shakes.
    Fitting a line to either one alone gives the wrong answer, and averaging the
    readings gives a third wrong answer.

WHAT THE ESTIMATOR HAS TO FIND, HAVING BEEN TOLD NONE OF IT
    b[p]    each thermometer's fixed offset
    s[p]    each thermometer's wobble
    the latent line through the truth

The three depend on each other, which is why it is a fit and not a formula:
offsets cannot be removed until the shared line is known, the shared line cannot
be drawn until the offsets are removed, and the weights cannot be set until the
residuals around that line are known. Below, they are found by starting
anywhere and going round the loop; the sampler does the same thing without
stopping at integers.
"""
from __future__ import annotations

import numpy as np

t = np.array([1.0, 2.0, 3.0])
A = np.array([21.0, 22.0, 23.0])
B = np.array([15.0, 20.0, 19.0])
TRUTH = np.array([19.0, 20.0, 21.0])       # only used to check the answer


def ols(t, y, w=None):
    """Slope and intercept of a (optionally weighted) straight line."""
    w = np.ones_like(y) if w is None else w
    tb = np.sum(w * t) / np.sum(w)
    yb = np.sum(w * y) / np.sum(w)
    beta = np.sum(w * (t - tb) * (y - yb)) / np.sum(w * (t - tb) ** 2)
    return beta, yb - beta * tb


def main():
    print("=" * 68)
    print("STEP 0   what a line fit on one series gives")
    print("=" * 68)
    print(f"  A alone            slope {ols(t, A)[0]:+.3f} /day")
    print(f"  B alone            slope {ols(t, B)[0]:+.3f} /day")
    print(f"  average of A and B slope {ols(t, (A + B) / 2)[0]:+.3f} /day")
    print("  Three answers from three defensible choices, none of them +1.0.")

    # ---------------------------------------------------------------- offset
    print("\n" + "=" * 68)
    print("STEP 1   the offset, and where the 2 comes from")
    print("=" * 68)
    gap = A - B
    print(f"  gap A-B by day     {gap[0]:.0f}, {gap[1]:.0f}, {gap[2]:.0f}"
          f"     mean {gap.mean():.1f}")
    print("  The gap is noisy day to day, but it does not trend: it is one")
    print("  constant seen through two lots of wobble. Its mean estimates the")
    print("  DIFFERENCE of the offsets, which is all the data can identify --")
    print("  add 5 to both thermometers' offsets and lower the latent line by 5")
    print("  and every prediction is unchanged.")
    print(f"\n      b_A - b_B = {gap.mean():.1f}")
    print("\n  One more equation is needed to split that difference into two")
    print("  numbers, and there is no evidence for it, so a convention is used:")
    print("  make the offsets sum to zero (pm.ZeroSumNormal in the real model).")
    bA, bB = gap.mean() / 2, -gap.mean() / 2
    print(f"      b_A + b_B = 0     ->   b_A = {bA:+.1f},  b_B = {bB:+.1f}")
    print("\n  That is the 2. It is half the mean gap between the two series.")
    print("  It is NOT a claim that A reads two degrees high in reality -- it")
    print("  says A reads two degrees above the midpoint of the two. The whole")
    print("  latent line can be wrong by a constant and the SLOPE is untouched,")
    print("  which is the only quantity being reported.")

    Ac, Bc = A - bA, B - bB
    print(f"\n  A - {bA:.0f} = {Ac}")
    print(f"  B + {-bB:.0f} = {Bc}")
    print("  Both on one scale now. Note each series' own slope is unchanged:")
    print(f"      A {ols(t, A)[0]:+.3f} -> {ols(t, Ac)[0]:+.3f}"
          f"      B {ols(t, B)[0]:+.3f} -> {ols(t, Bc)[0]:+.3f}")
    print("  Subtracting a constant cannot tilt a line. That is the reason a")
    print("  biased product is still usable evidence about a trend.")

    # ----------------------------------------------------------------- loop
    print("\n" + "=" * 68)
    print("STEP 2   the wobble, and the loop that finds it")
    print("=" * 68)
    print("  Wobble is not measured against the truth -- the truth is unknown.")
    print("  It is measured against the SHARED line, as the root-mean-square of")
    print("  that thermometer's own residuals. So the line must exist first,")
    print("  which is why this iterates.\n")

    tt = np.concatenate([t, t])
    yy = np.concatenate([Ac, Bc])
    w = np.ones(6)                       # round 0: everyone weighted equally

    for k in range(4):
        beta, alpha = ols(tt, yy, w)
        L = alpha + beta * t
        sA = np.sqrt(np.mean((Ac - L) ** 2))
        sB = np.sqrt(np.mean((Bc - L) ** 2))
        print(f"  round {k}   line {alpha + beta:.2f}, {alpha + 2*beta:.2f}, "
              f"{alpha + 3*beta:.2f}     slope {beta:+.4f}")
        print(f"            residuals A  "
              f"{'  '.join(f'{v:+.2f}' for v in Ac - L)}   -> s_A {sA:.3f}")
        print(f"            residuals B  "
              f"{'  '.join(f'{v:+.2f}' for v in Bc - L)}   -> s_B {sB:.3f}")
        print(f"            weights 1/s^2   A {1/sA**2:8.1f}   B {1/sB**2:8.1f}"
              f"     ratio {sB**2/sA**2:.0f} : 1\n")
        w = np.concatenate([np.full(3, 1 / sA ** 2), np.full(3, 1 / sB ** 2)])

    print("  Round 0 weights both equally and gets +1.5 -- the wrong answer, and")
    print("  the same one averaging gives. Each round scores the thermometers on")
    print("  how well they sit on the current line, reweights, and redraws it.")
    print("  A is consistent, so its residuals shrink and its weight climbs; B's")
    print("  do not. The line converges onto A without A ever being declared")
    print("  correct, and B is never discarded -- it is quieted.")

    print(f"\n  estimated latent line   "
          f"{'  '.join(f'{v:.2f}' for v in alpha + beta * t)}")
    print(f"  truth (never used)      {'  '.join(f'{v:.2f}' for v in TRUTH)}")
    print(f"  estimated slope {beta:+.4f} /day   truth +1.0000 /day")

    # ----------------------------------------------------------- what differs
    print("\n" + "=" * 68)
    print("WHERE THE REAL MODEL DIFFERS")
    print("=" * 68)
    print("  * It does not iterate to a single answer; it samples all the")
    print("    unknowns jointly and returns a distribution, which is where the")
    print("    credible interval comes from. A point estimate like the one above")
    print("    cannot tell you whether the slope is distinguishable from zero.")
    print("  * s_A here is heading for 0, which would give A infinite weight --")
    print("    an artefact of three tidy points. A HalfNormal prior on s keeps it")
    print("    away from zero, and a StudentT likelihood stops one bad vintage")
    print("    from dragging the latent line.")
    print("  * The products do not share years the way these thermometers do.")
    print("    AAFC ends 2020 and ESRI starts 2017, so the mean gap in STEP 1 is")
    print("    estimated from ONE overlapping vintage rather than three. That is")
    print("    the weakest joint in the national fit, and a 2025 AAFC vintage")
    print("    would give a second overlap year and materially improve it.")


if __name__ == "__main__":
    main()
