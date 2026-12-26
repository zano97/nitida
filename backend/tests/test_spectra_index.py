"""Which pixel is this: the one answer used by the map, the plots, the picker and the exports.

Every synthetic spectrum carries the number of the place it was measured at (pixel 12 reads
12000, 12001, ...), so a value that ends up in the wrong pixel is always noticed.
"""
import numpy as np
import pandas as pd
import pytest

from core.spectra import SpectraIndex, snap_map_axes

SHIFT = np.array([100.0, 200.0, 300.0, 400.0])
XS, YS = (-5.0, -2.5, 0.0, 2.5, 5.0), (-2.5, 0.0, 2.5)
GRID = [(x, y) for y in YS for x in XS]          # 5 columns, 3 rows; the centre is number 7


def table(places, shift=SHIFT):
    """One spectrum per place, in the long format of the file loaders."""
    return pd.DataFrame([(x, y, s, 1000.0 * i + j) for i, (x, y) in enumerate(places) for j, s in enumerate(shift)],
                        columns=["x", "y", "Raman_shift", "Intensity"])


def load(data):
    """What a file goes through: the grid is settled once, then indexed."""
    return SpectraIndex(snap_map_axes(data))


def order_of(name):
    rows = [GRID[5 * j:5 * j + 5] for j in range(3)]
    return {
        "row by row": GRID,
        "column by column": [(x, y) for x in XS for y in YS],
        "there and back": rows[0] + rows[1][::-1] + rows[2],
        "from the last corner": GRID[::-1],
        "at random": [GRID[i] for i in np.random.default_rng(1).permutation(len(GRID))],
    }[name]


ORDERS = ("row by row", "column by column", "there and back", "from the last corner", "at random")


def assert_every_place_has_its_own_spectrum(index, places):
    """``places[i]`` is where spectrum ``i`` was measured."""
    assert len(index) == len(places)
    numbers = [index.nearest(x, y) for x, y in places]
    assert sorted(numbers) == list(range(len(places)))
    expected = 1000.0 * np.arange(len(places))[:, None] + np.arange(len(SHIFT))
    for i, (pixel, place) in enumerate(zip(numbers, places)):
        assert index.coords(pixel) == pytest.approx(place, abs=1e-6)
        assert index.nearest(*index.coords(pixel)) == pixel
        np.testing.assert_array_equal(index.spectrum(pixel)[1], expected[i])
    (group,) = index.groups()
    np.testing.assert_array_equal(group.shift, SHIFT)
    np.testing.assert_array_equal(group.intensity[np.argsort(group.pixels)][numbers], expected)


# ───────────────────────── every pixel keeps its spectrum ─────────────────────────

@pytest.mark.parametrize("order", ORDERS)
def test_every_pixel_keeps_its_spectrum_in_any_scan_order(order):
    places = order_of(order)
    index = load(table(places))
    assert_every_place_has_its_own_spectrum(index, places)
    assert (index.xs.tolist(), index.ys.tolist()) == (list(XS), list(YS)) and index.is_grid


@pytest.mark.parametrize("order", ORDERS)
def test_a_file_sorted_by_raman_shift_gives_the_same_pixels(order):
    """All the pixels at 100 cm^-1 first, then all of them at 200..."""
    places = order_of(order)
    index = load(table(places).sort_values("Raman_shift", kind="stable"))
    assert_every_place_has_its_own_spectrum(index, places)


def test_lines_in_any_order_give_the_same_pixels():
    index = load(table(GRID).sample(frac=1.0, random_state=3))
    assert_every_place_has_its_own_spectrum(index, GRID)


@pytest.mark.parametrize("by_shift", [False, True])
def test_pixels_are_numbered_in_the_order_of_the_file(by_shift):
    data = table(order_of("at random"))
    index = load(data.sort_values("Raman_shift", kind="stable") if by_shift else data)
    assert [int(index.spectrum(p)[1][0]) // 1000 for p in range(len(index))] == list(range(len(GRID)))


def test_missing_pixels_leave_the_others_where_they_are():
    places = [place for i, place in enumerate(GRID) if i not in (3, 7, 14)]
    index = load(table(places))
    assert_every_place_has_its_own_spectrum(index, places)
    assert (index.xs.tolist(), index.ys.tolist()) == (list(XS), list(YS))


def test_a_scan_stopped_half_way_keeps_its_pixels():
    places = GRID[:12]
    assert_every_place_has_its_own_spectrum(load(table(places)), places)


# ───────────────────────── stage coordinates are measurements ─────────────────────────

def test_a_centre_written_as_minus_2_6e_15_is_zero():
    noisy = [(x or -2.6e-15, y or -2.6e-15) for x, y in GRID]
    index = load(table(noisy))
    assert_every_place_has_its_own_spectrum(index, GRID)
    assert (index.xs.tolist(), index.ys.tolist()) == (list(XS), list(YS))
    assert index.coords(index.nearest(0.0, 0.0)) == (0.0, 0.0)


def test_a_column_written_in_two_ways_is_one_column():
    places = [(float(x), float(y)) for y in range(-10, -6) for x in range(-10, -6)]
    noisy = [(x + 1e-14 * (i % 3 == 1), y - 1e-14 * (i % 2)) for i, (x, y) in enumerate(places)]
    assert {x for x, _ in noisy} >= {-9.0, -8.99999999999999}
    index = load(table(noisy))
    assert_every_place_has_its_own_spectrum(index, places)
    assert index.xs.tolist() == index.ys.tolist() == [-10.0, -9.0, -8.0, -7.0]


@pytest.mark.parametrize("step", [0.1, 0.25, 2.5, 100.0])
def test_a_stage_that_misses_its_position_by_a_few_percent_still_gives_a_grid(step):
    places = [(step * i, step * j) for j in range(9) for i in range(12)]
    noise = np.random.default_rng(4).normal(0.0, 0.03 * step, (len(places), 2))
    index = load(table([(x + dx, y + dy) for (x, y), (dx, dy) in zip(places, noise)]))
    assert (len(index.xs), len(index.ys)) == (12, 9)
    for i, place in enumerate(places):
        assert int(index.spectrum(index.nearest(*place))[1][0]) // 1000 == i


def test_points_picked_by_hand_keep_their_coordinates():
    places = [(12.0, 40.0), (13.0, 75.0), (48.0, 20.0), (80.0, 55.0), (95.0, 90.0)]
    assert_every_place_has_its_own_spectrum(load(table(places)), places)


# ───────────────────────── the same place measured twice ─────────────────────────

@pytest.mark.parametrize("again", [1, len(GRID)], ids=["at once", "at the end"])
def test_a_place_measured_twice_is_one_pixel_with_the_average(again):
    places = GRID[:again] + [GRID[0]] + GRID[again:]
    index = load(table(places))
    assert len(index) == len(GRID)
    np.testing.assert_array_equal(index.spectrum(index.nearest(*GRID[0]))[1], 500.0 * again + np.arange(4))
    others = [int(index.spectrum(index.nearest(*place))[1][0]) // 1000 for place in GRID[1:]]
    assert others == [i for i in range(1, len(places)) if i != again]


def test_a_place_measured_twice_with_float_noise_is_still_one_pixel():
    index = load(table([(x or -2.6e-15, y) for x, y in GRID] + [(0.0, 0.0)]))
    assert index.xs.tolist() == list(XS)
    assert len(index) == len(GRID)


# ───────────────────────── nearest and centre ─────────────────────────

def test_nearest_is_the_pixel_a_point_falls_on():
    index = load(table(GRID))
    assert index.coords(index.nearest(1.2, -1.3)) == (0.0, -2.5)
    assert index.coords(index.nearest(1.3, -1.2)) == (2.5, 0.0)
    assert index.coords(index.nearest(1e6, -1e6)) == (5.0, -2.5)


def test_nearest_of_an_empty_cell_is_the_closest_pixel_that_exists():
    index = load(table([place for place in GRID if place not in ((5.0, 2.5), (5.0, 0.0), (2.5, 2.5))]))
    assert index.coords(index.nearest(5.0, 2.4)) == (2.5, 0.0)


def test_nearest_of_no_position_is_no_pixel():
    index = load(table(GRID))
    assert index.nearest(float("nan"), 0.0) is None and index.nearest(0.0, float("inf")) is None


@pytest.mark.parametrize("order", ORDERS)
def test_the_centre_is_the_central_pixel(order):
    index = load(table(order_of(order)))
    assert index.coords(index.centre()) == (0.0, 0.0)


def test_the_centre_does_not_move_when_the_first_pixel_is_missing():
    index = load(table(GRID[1:]))
    assert index.coords(index.centre()) == (0.0, 0.0)


def test_without_a_central_pixel_the_centre_is_one_of_those_around_it():
    index = load(table([place for place in GRID if place != (0.0, 0.0)]))
    assert np.hypot(*index.coords(index.centre())) == 2.5


# ───────────────────────── files that are not maps ─────────────────────────

def test_a_collection_is_a_row_of_numbered_spectra():
    places = [(float(i), 0.0) for i in range(7)]
    index = load(table(places))
    assert_every_place_has_its_own_spectrum(index, places)
    assert index.centre() == 3 and not index.is_grid


def test_a_single_spectrum_is_pixel_zero_wherever_you_ask():
    index = load(table([(0.0, 0.0)]))
    assert_every_place_has_its_own_spectrum(index, [(0.0, 0.0)])
    assert index.centre() == 0 == index.nearest(12.0, -7.0) and not index.is_grid


def test_an_empty_table_has_no_pixels():
    index = load(table([]).astype(float))
    assert len(index) == 0 and index.centre() is None and index.nearest(0.0, 0.0) is None and index.groups() == []


# ───────────────────────── the spectra themselves ─────────────────────────

def test_a_descending_axis_is_read_in_ascending_order():
    index = load(table(GRID, shift=SHIFT[::-1]))
    shift, value = index.spectrum(2)
    np.testing.assert_array_equal(shift, SHIFT)
    np.testing.assert_array_equal(value, [2003.0, 2002.0, 2001.0, 2000.0])
    np.testing.assert_array_equal(index.groups()[0].intensity[2], value)


def test_spectra_with_different_axes_are_kept_apart():
    longer = table(GRID[6:], shift=np.append(SHIFT, 500.0))
    longer["Intensity"] += 6000.0
    index = load(pd.concat([table(GRID[:6]), longer], ignore_index=True))
    short, long = index.groups()
    assert (short.pixels.tolist(), long.pixels.tolist()) == (list(range(6)), list(range(6, 15)))
    for group in (short, long):
        for pixel, values in zip(group.pixels, group.intensity):
            shift, expected = index.spectrum(pixel)
            np.testing.assert_array_equal(group.shift, shift)
            np.testing.assert_array_equal(values, expected)
            assert expected[0] == 1000.0 * pixel


def test_changing_a_spectrum_does_not_change_the_data():
    data = table(GRID)
    before, index = data.copy(), load(data)
    for values in (*index.spectrum(4), index.groups()[0].intensity):
        values[:] = -1.0
    np.testing.assert_array_equal(index.spectrum(4)[1], 4000.0 + np.arange(4))
    pd.testing.assert_frame_equal(data, before)
