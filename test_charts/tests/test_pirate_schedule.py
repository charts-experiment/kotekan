"""CPU tests of the WP11 pirate minichunk emission schedule (Python mirror).

    PYTHONPATH=. ~/miniconda3/envs/kotekan_test/bin/python -m unittest \
        test_charts.tests.test_pirate_schedule -v

`iq.PirateEmissionSchedule` mirrors WP11_MINICHUNK_COPY_PLAN.md section 3.1 (written from the
rule, not from the C++). These tests check it against the expected table of section 3.4 for
every plan of the GPU test, against a second, independent formulation of the rule on 10 000
random forward sequences (invariants I1-I5 of section 3.3 and the beamformer's slot-opening
set), and its error cases. Synthetic verification only.
"""

from __future__ import annotations

import random
import unittest

from test_charts.sim import int4_quantizer as iq

SEQ = iq.SEQ_PER_SAMPLE
MC = iq.MINICHUNK

# Plans of section 6.3 as FRB sample starts, with (T_raw, W, G).
PLANS = {
    "U": ([2040, 2042, 2044, 2046, 2048, 2050, 2149, 2151, 2303, 2305, 2853, 3071, 3594, 3838,
           3840, 3842, 3844, 4355, 4608], 640, 3, 400),
    "R": ([2040, 2042, 2044, 2046, 2048, 2050, 2552, 2554, 2556, 2558, 2560, 2562, 3064, 3066,
           3068, 3070, 3072, 3074, 3428], 640, 3, 6),
    "P": ([6048, 6096, 6144, 6192, 6240, 6288, 6336, 6384, 7152, 7200, 7680], 15360, 2, 20),
    "A2": ([2048, 2050, 2052, 2054, 2303, 2305, 4096, 4098, 4352], 640, 3, 1000),
    "Z": (list(range(2000, 2020, 2)), 640, 3, 400),
    "BP": ([2040, 2042, 2044, 2046] + [2048 + 256 * i for i in range(40)], 640, 3, 400),
}

# Section 3.4: emitted (m, frame, unwritten), discarded (m, frame), never opened.
EXPECTED = {
    "U": ([(8, 9, 247), (9, 10, 253), (11, 12, 253), (12, 12, 255), (14, 14, 252),
           (15, 17, 250), (17, 18, 254)], [(7, 4)], {10, 13, 16}),
    "R": ([(8, 6, 252), (10, 12, 252), (12, 18, 252)], [(7, 4), (9, 10), (11, 16)], set()),
    "P": ([(24, 8, 0), (25, 8, 224), (27, 9, 240), (28, 10, 176)], [(23, 2)], {26, 29}),
    "A2": ([(16, 8, 252)], [(8, 5), (9, 6)], set(range(10, 16))),
    "Z": ([], [], set()),
    "BP": ([(8 + i, 5 + i, 254) for i in range(39)], [(7, 4)], set()),
}


def run_plan(starts, t_raw, w, g):
    decisions = []
    emitted = iq.plan_emissions([SEQ * s for s in starts], t_raw, w, g, decisions)
    return emitted, decisions


def oracle(starts, t_raw, w, g):
    """Second formulation of the rule, from whole-sequence facts rather than a state machine.
    Returns (handled {m: (frame, eligible, unwritten)}, opened {m: frame})."""
    n_time = t_raw // SEQ
    written, opened = {}, {}
    for i, s in enumerate(starts):
        for x in range(s, s + n_time):
            written.setdefault(x // MC, set()).add(x % MC)
            opened.setdefault(x // MC, i)
    # statistics epochs: frame index of the epoch start for every frame
    epoch_start, warm = [], {}
    for i, s in enumerate(starts):
        new = i == 0 or ((s - starts[i - 1] - n_time) * SEQ) // t_raw >= g
        epoch_start.append(i if new else epoch_start[-1])
    for i, s in enumerate(starts):
        e = epoch_start[i]
        if i - e == w:                      # the (W+1)-th frame of the epoch
            warm[e] = s
    handled, started = {}, False
    for m in sorted(opened):
        i = opened[m]
        e = epoch_start[i]
        warm_frame = e + w
        ok = e in warm and warm_frame <= i and MC * m >= warm[e]
        eligible = ok and (started or m % 8 == 0)
        started = started or eligible
        later = [j for j in range(i + 1, len(starts)) if starts[j] // MC > m]
        if later:
            handled[m] = (later[0], eligible, MC - len(written[m]))
    return handled, opened


class PlanTable(unittest.TestCase):
    def test_section_3_4_table(self):
        for name, (starts, t_raw, w, g) in PLANS.items():
            with self.subTest(plan=name):
                emitted, decisions = run_plan(starts, t_raw, w, g)
                exp_emit, exp_disc, exp_never = EXPECTED[name]
                self.assertEqual([(m, i, u) for i, m, _, u in emitted], exp_emit)
                self.assertTrue(all(seq == m * iq.MINICHUNK_SEQ for _, m, seq, _ in emitted))
                disc = [(m, i) for i, d in enumerate(decisions)
                        for m, e, _ in d["handled"] if not e]
                self.assertEqual(disc, exp_disc)
                opened = {m for d in decisions for m in d["opened"]}
                lo, hi = min(opened), max(opened)
                self.assertEqual(set(range(lo, hi + 1)) - opened, exp_never)

    def test_plan_r_resets(self):
        _, decisions = run_plan(*PLANS["R"])
        self.assertEqual([i for i, d in enumerate(decisions) if d["reset"]], [6, 12, 18])

    def test_plan_z_keeps_m7_open(self):
        emitted, decisions = run_plan(*PLANS["Z"])
        self.assertEqual(emitted, [])
        self.assertEqual(decisions[-1]["ml"], 7)
        self.assertEqual(sum(len(d["handled"]) for d in decisions), 0)


class Invariants(unittest.TestCase):
    N_SEQUENCES = 10_000

    def random_plan(self, rng):
        t_raw = 320 * rng.randint(2, 48)
        n_time = t_raw // SEQ
        w, g = rng.randint(1, 6), rng.randint(1, 30)
        s = rng.randint(0, 40 * MC)
        starts = []
        for _ in range(rng.randint(1, 60)):
            starts.append(s)
            r = rng.random()
            gap = 0 if r < 0.6 else rng.randint(0, 3 * MC) if r < 0.95 else \
                rng.randint(0, (g + 2) * n_time)
            s += n_time + gap
        return starts, t_raw, w, g

    def test_invariants_random(self):
        rng = random.Random(20261129)
        n_emitted = n_discarded = n_double = 0
        for k in range(self.N_SEQUENCES):
            starts, t_raw, w, g = self.random_plan(rng)
            n_time = t_raw // SEQ
            ctx = dict(k=k, t_raw=t_raw, w=w, g=g, starts=starts[:8])
            emitted, decisions = run_plan(starts, t_raw, w, g)
            handled_o, opened_o = oracle(starts, t_raw, w, g)
            sched_open, open_prev, seen_opened, handled_m = None, None, set(), set()
            for i, d in enumerate(decisions):
                # I1
                self.assertLessEqual(len(d["handled"]), 2, ctx)
                self.assertLessEqual(len(d["opened"]), 2, ctx)
                n_double += len([1 for _, e, _ in d["handled"] if e]) == 2
                # beamformer slot-opening set: max(mf, open + 1) .. ml
                lo = d["mf"] if open_prev is None else max(d["mf"], open_prev + 1)
                self.assertEqual(d["opened"], list(range(lo, d["ml"] + 1)), ctx)
                self.assertEqual(d["open_before"], open_prev, ctx)
                open_prev = d["ml"]
                for m, e, u in d["handled"]:
                    # I2: opened by an earlier frame; I4: 0 <= unwritten <= 255
                    self.assertIn(m, seen_opened, ctx)
                    self.assertNotIn(m, d["opened"], ctx)
                    self.assertTrue(0 <= u <= 255, ctx)
                    self.assertLess(m, d["mf"], ctx)
                    self.assertEqual(handled_o[m], (i, e, u), ctx)
                    handled_m.add(m)
                    n_discarded += not e
                seen_opened |= set(d["opened"])
                self.assertLessEqual(len(seen_opened - handled_m), 2, ctx)
            # every m the oracle hands is handled, nothing else
            self.assertEqual(handled_m, set(handled_o), ctx)
            self.assertEqual(seen_opened, set(opened_o), ctx)
            # I3
            ms = [m for _, m, _, _ in emitted]
            self.assertEqual(ms, sorted(set(ms)), ctx)
            if ms:
                self.assertEqual(ms[0] % 8, 0, ctx)
            n_emitted += len(ms)
            # I5: a minichunk whose last sample is written by frame i is handled by frame
            # i + 1 (if it exists); if frames i0..i that wrote it are contiguous and i0 wrote
            # its first sample, nothing of it is unwritten
            for i in range(len(starts) - 1):
                last = starts[i] + n_time - 1
                for m in range(starts[i] // MC, last // MC + 1):
                    if MC * m + MC - 1 > last or m not in opened_o:
                        continue
                    self.assertEqual(handled_o[m][0], i + 1, ctx)
                    i0 = opened_o[m]
                    if starts[i0] <= MC * m and all(starts[j + 1] == starts[j] + n_time
                                                    for j in range(i0, i)):
                        self.assertEqual(handled_o[m][2], 0, ctx)
        self.assertGreater(n_emitted, 10_000)
        self.assertGreater(n_discarded, 100)
        self.assertGreater(n_double, 10)

    def test_contiguous_one_per_minichunk(self):
        """I5: contiguous frames, any T: one emission per 256 samples once warm and aligned."""
        for t_raw in (640, 960, 3200, 15360):
            n_time = t_raw // SEQ
            starts = [8 * MC * 3 + n_time * i for i in range(60 * MC // n_time)]
            emitted, decisions = run_plan(starts, t_raw, 2, 20)
            ms = [m for _, m, _, _ in emitted]
            self.assertEqual(ms, list(range(ms[0], ms[0] + len(ms))))
            self.assertEqual(ms[0] % 8, 0)
            for i, m, _, u in emitted:
                self.assertEqual(u, 0)
                self.assertLessEqual(starts[i - 1], MC * m + MC - 1)
                self.assertLessEqual(MC * m + MC - 1, starts[i - 1] + n_time - 1)


class Errors(unittest.TestCase):
    def test_bad_seq(self):
        for bad in (-320, 321, 1):
            s = iq.PirateEmissionSchedule(640, 3, 400)
            with self.assertRaisesRegex(ValueError, "must be >= 0 and a multiple of 320"):
                s.next_frame(bad)

    def test_overlap_and_back(self):
        s = iq.PirateEmissionSchedule(640, 3, 400)
        s.next_frame(320 * 2048)
        with self.assertRaisesRegex(ValueError, "goes back or overlaps"):
            s.next_frame(320 * 2049)                 # overlaps (expected 2050)
        s2 = iq.PirateEmissionSchedule(640, 3, 400)
        s2.next_frame(320 * 2048)
        with self.assertRaisesRegex(ValueError, "goes back or overlaps"):
            s2.next_frame(320 * 2000)                # back
        s2.next_frame(320 * 2050)                    # exactly contiguous is fine
        s2.next_frame(320 * 2052 + 320 * 100)        # forward gap is fine

    def test_bad_params(self):
        for args in ((0, 3, 4), (480, 3, 4), (15680, 3, 4), (640, 0, 4), (640, 3, 0)):
            with self.assertRaises(ValueError):
                iq.PirateEmissionSchedule(*args)


if __name__ == "__main__":
    unittest.main()
