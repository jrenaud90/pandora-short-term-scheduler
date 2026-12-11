"""Tests for the roll module: get_best_roll_per_visit and its helpers.

The search is pandoravisibility's; what is tested here is the visit rule
built around it: one call per target per visit, which minutes are scored
and how much each counts, which keepout model applies, which gaps count as
visible, and that the roll lands on every sequence of the target.
"""

# Third-party
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from pandoravisibility import Visibility
from pandoravisibility.roll import RollCriterion, RollTable, select_roll

# First-party/Local
from shortschedule.models import ObservationSequence, Visit
from shortschedule.roll import (
    fill_tolerated_gaps,
    get_best_roll_per_visit,
    held_roll,
)

T0 = Time("2026-07-16T00:00:00", scale="utc")


def _make_seq(
    sid, target, start_min, duration_min, ra=10.0, dec=20.0, priority=1
):
    start = T0 + start_min * u.min
    return ObservationSequence(
        id=sid,
        target=target,
        priority=priority,
        start_time=start,
        stop_time=start + duration_min * u.min,
        ra=ra,
        dec=dec,
        payload_params={},
    )


def _minutes(times):
    return np.rint((times - T0).to_value(u.min)).astype(int)


class _RecordingVisibility:
    """A get_visibility that records the roll searches asked of it.

    Answers ``roll_deg`` (a number, or a function of the call count) and
    marks visible whatever ``visible`` says of the times, everything by
    default.
    """

    def __init__(self, roll_deg=30.0, visible=None):
        self.calls = []
        self.roll_deg = roll_deg
        self.visible = visible

    def get_visibility(
        self,
        coord,
        times,
        roll=None,
        *,
        optimize_roll=False,
        roll_step=None,
        min_power_frac=None,
        weights=None
    ):
        assert optimize_roll and roll is None, "the visit rule searches"
        self.calls.append(
            dict(
                coord=coord,
                times=times,
                roll_step=roll_step,
                min_power_frac=min_power_frac,
                weights=weights,
            )
        )
        visible = (
            np.ones(len(times), dtype=bool)
            if self.visible is None
            else self.visible(times)
        )
        roll = (
            self.roll_deg(len(self.calls))
            if callable(self.roll_deg)
            else self.roll_deg
        )
        return {
            # Echoed per timestep, as pandoravisibility v2.0.0 does.
            "roll_deg": np.full(len(times), float(roll)),
            "n_visible": int(visible.sum()),
            "visible": visible,
            "boresight_visible": visible,
            "n_st_pass": visible.astype(int),
            "solar_power_frac": np.where(visible, 1.0, np.nan),
        }


def test_same_target_in_a_visit_shares_one_roll():
    vis = _RecordingVisibility(roll_deg=30.0)
    visit = Visit(
        "v1", [_make_seq("s1", "A", 0, 10), _make_seq("s2", "A", 100, 10)]
    )
    result = get_best_roll_per_visit(visit, vis)
    assert len(vis.calls) == 1
    assert set(result) == {"A"}
    assert [seq.roll for seq in visit.sequences] == [30.0, 30.0]


def test_targets_in_a_visit_are_solved_independently():
    vis = _RecordingVisibility(roll_deg=lambda n: 10.0 * n)
    visit = Visit(
        "v1",
        [
            _make_seq("s1", "A", 0, 10, ra=10.0),
            _make_seq("s2", "B", 20, 10, ra=50.0),
            _make_seq("s3", "A", 40, 10, ra=10.0),
        ],
    )
    get_best_roll_per_visit(visit, vis)
    assert len(vis.calls) == 2
    assert [call["coord"].ra.deg for call in vis.calls] == [10.0, 50.0]
    rolls = {seq.target: seq.roll for seq in visit.sequences}
    assert rolls == {"A": 10.0, "B": 20.0}


def test_same_target_in_another_visit_gets_its_own_roll():
    vis = _RecordingVisibility(roll_deg=lambda n: 10.0 * n)
    first = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    second = Visit("v2", [_make_seq("s2", "A", 500, 10)])
    get_best_roll_per_visit(first, vis)
    get_best_roll_per_visit(second, vis)
    assert first.sequences[0].roll != second.sequences[0].roll


def test_scored_minutes_are_scheduled_plus_margin():
    vis = _RecordingVisibility()
    visit = Visit(
        "v1", [_make_seq("s1", "A", 0, 10), _make_seq("s2", "A", 60, 10)]
    )
    result = get_best_roll_per_visit(visit, vis, growth_margin_minutes=5)
    call = vis.calls[0]
    expected = np.concatenate([np.arange(-5, 15), np.arange(55, 75)])
    np.testing.assert_array_equal(_minutes(call["times"]), expected)
    scheduled = result["A"]["scheduled"]
    np.testing.assert_array_equal(
        _minutes(call["times"])[scheduled],
        np.concatenate([np.arange(0, 10), np.arange(60, 70)]),
    )
    # 20 margin minutes, so a scheduled minute outweighs all of them.
    np.testing.assert_array_equal(call["weights"], np.where(scheduled, 21, 1))


def test_without_margin_every_minute_weighs_one():
    vis = _RecordingVisibility()
    visit = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    get_best_roll_per_visit(visit, vis)
    call = vis.calls[0]
    np.testing.assert_array_equal(_minutes(call["times"]), np.arange(10))
    np.testing.assert_array_equal(call["weights"], np.ones(10, dtype=int))


def test_roll_step_and_floor_are_forwarded():
    vis = _RecordingVisibility()
    visit = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    get_best_roll_per_visit(visit, vis, roll_step=2.0, min_power_frac=0.68)
    call = vis.calls[0]
    assert call["roll_step"] == 2.0 * u.deg
    assert call["min_power_frac"] == 0.68


def test_n_scheduled_visible_counts_scheduled_minutes_only():
    def only_margin(times):
        minutes = _minutes(times)
        return (minutes < 0) | (minutes >= 10)

    vis = _RecordingVisibility(visible=only_margin)
    visit = Visit("v1", [_make_seq("s1", "A", 0, 10)])
    result = get_best_roll_per_visit(visit, vis, growth_margin_minutes=5)
    assert result["A"]["n_visible"] == 10
    assert result["A"]["n_scheduled_visible"] == 0
    assert visit.sequences[0].roll == 30.0


def test_occultation_model_only_for_a_target_that_is_not_main():
    """Priority plays no part: a priority-1 target that is not main
    takes the occultation model, a priority-0 main target does not."""
    nominal, strict = _RecordingVisibility(), _RecordingVisibility()
    not_main = Visit(
        "v1",
        [
            _make_seq("s1", "A", 0, 10, priority=1),
            _make_seq("s2", "A", 60, 10, priority=1),
        ],
    )
    get_best_roll_per_visit(not_main, nominal, occultation_visibility=strict)
    assert (len(nominal.calls), len(strict.calls)) == (0, 1)

    nominal, strict = _RecordingVisibility(), _RecordingVisibility()
    main = Visit(
        "v1",
        [
            _make_seq("s1", "A", 0, 10, priority=0),
            _make_seq("s2", "A", 60, 10, priority=0),
        ],
    )
    for seq in main.sequences:
        seq.is_main = True
    get_best_roll_per_visit(main, nominal, occultation_visibility=strict)
    assert (len(nominal.calls), len(strict.calls)) == (1, 0)


# =====================================================================
# The roll table path (pandoravisibility >= 2.2.0)
# =====================================================================
TLE1 = "1 67395U 80229J   26196.69732639  .00000000  00000-0  37770-3 0    00"
TLE2 = "2 67395  97.8056 194.9117 0006480  50.2285  39.6294 14.88117629    09"


def _gap_table(limb=(), tracker=(), sun=(), radiator=(), n=30, warn=()):
    """A one-roll table over ``n`` minutes failing the given minutes."""
    shape = (1, n)

    def failing(minutes):
        ok = np.ones(n, dtype=bool)
        ok[list(minutes)] = False
        return ok

    criteria = [
        RollCriterion(
            name, False, 0.0, "warn" if name in warn else "drop", None
        )
        for name in ("star_tracker", "radiator")
    ]
    passed = {
        "star_tracker": failing(tracker)[np.newaxis],
        "radiator": failing(radiator)[np.newaxis],
    }
    return RollTable(
        roll_degs=np.array([0.0]),
        sample_weights=np.ones(n, dtype=int),
        boresight={
            "moon": np.ones(n, dtype=bool),
            "sun": failing(sun),
            "earthlimb": failing(limb),
        },
        criteria=criteria,
        metric={name: np.zeros(shape) for name in passed},
        passed=passed,
        score={name: np.ones(shape) for name in passed},
        evaluated={name: np.ones(1, dtype=bool) for name in passed},
        tracker_ok=[passed["star_tracker"], passed["star_tracker"]],
        solar=np.ones(shape),
    )


def _filled(table, blocks=None, st=16, limb=6):
    blocks = np.zeros(table.sample_weights.size) if blocks is None else blocks
    return fill_tolerated_gaps(table, table.visible(), blocks, st, limb)[0]


def test_limb_and_tracker_gaps_up_to_their_tolerance_are_filled():
    assert _filled(_gap_table(limb=range(5, 11))).all()
    assert not _filled(_gap_table(limb=range(5, 12)))[5:12].any()
    assert _filled(_gap_table(tracker=range(5, 21))).all()
    assert not _filled(_gap_table(tracker=range(5, 22)))[5:22].any()


def test_a_gap_touching_both_takes_the_smaller_tolerance():
    assert _filled(_gap_table(limb=[5, 6], tracker=[7, 8, 9, 10])).all()
    mixed = _gap_table(limb=[5, 6], tracker=[7, 8, 9, 10, 11])
    assert not _filled(mixed)[5:12].any()


def test_other_failures_and_edges_are_never_tolerated():
    # The Sun, or a radiator set to "drop", inside the gap
    assert not _filled(_gap_table(limb=[5, 6], sun=[6]))[5:7].any()
    assert not _filled(_gap_table(tracker=[5, 6], radiator=[6]))[5:7].any()
    # A radiator that only warns leaves the minute visible
    assert _filled(_gap_table(radiator=[6], warn={"radiator"})).all()
    # A gap at either end of a block is not inside an observation
    blocks = np.repeat([0, 1], 15)
    table = _gap_table(limb=[0, 1, 13, 14, 15, 16])
    filled = _filled(table, blocks)
    assert not filled[[0, 1, 13, 14, 15, 16]].any()
    # Zero tolerances fill nothing
    assert not _filled(_gap_table(limb=[5]), st=0, limb=0)[5]


def test_the_table_path_holds_the_roll_select_roll_picks():
    """A real model: the roll held is select_roll's on the filled table,
    and the visibility reported is the raw one at that roll."""
    model = Visibility(TLE1, TLE2, use_trace_sweep=False)
    visit = Visit(
        "v1",
        [_make_seq("s1", "A", 0, 300, ra=300.0, dec=10.0)],
    )
    result = get_best_roll_per_visit(
        visit,
        model,
        roll_step=5.0,
        st_gap_tolerance=16,
        earthlimb_gap_tolerance=6,
    )["A"]
    times = T0 + np.arange(300) * u.min
    table = model.get_roll_table(
        SkyCoord(300.0, 10.0, unit="deg"),
        times,
        roll_step=5 * u.deg,
        weights=np.ones(300, dtype=int),
    )
    usable = fill_tolerated_gaps(table, table.visible(), np.zeros(300), 16, 6)
    row = select_roll(table, usable, model.roll_duration_tolerance)
    assert row is not None
    assert result["roll_deg"] == (table.roll_degs[row] + 180) % 360 - 180
    assert visit.sequences[0].roll == result["roll_deg"]
    np.testing.assert_array_equal(result["visible"], table.visible()[row])
    assert result["n_scheduled_visible"] == result["visible"].sum()
    assert result["blocked_by"] == []
    assert set(result["failures"]) == set(result["reactions"])
    assert np.isfinite(result["roll_score"])


def test_held_roll_matches_cleaned_names():
    visit = Visit("v1", [_make_seq("s1", "HD 1", 0, 10)])
    visit.sequences[0].roll = 12.0
    assert held_roll(visit, "HD_1") == 12.0
    assert held_roll(visit, "HD 2", default=-1.0) == -1.0
    assert held_roll(None, "HD 1") is None
