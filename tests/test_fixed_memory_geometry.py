import importlib
import unittest
import numpy as np


def record(name, day, *, family='BTC', entity='BTC', split='FIT', last=None):
    stamp = lambda d: f'2020-01-{d:02d}T00:00:00Z'
    return dict(record_id=name, family=family, entity_id=entity, group_id=entity,
        split=split, history_sampling={'kind': 'fixed', 'step_hours': 24},
        history_times=[stamp(day-2), stamp(day-1)], target_times=[stamp(last or day+1)],
        request={'origin': stamp(day), 'texts': [], 'forecast_offsets_hours': [24.]})


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('timeline_v2.fixed_memory'),
                             'current-data memory implementation is missing')
        self.g = importlib.import_module('timeline_v2.fixed_memory.geometry')

    def test_interpolates_only_consecutive_observed_points(self):
        values, mask = self.g.align_curve([0, 2, 4, 6], [1, 5, None, 13],
                                          [True, True, False, True], [-1, 0, 1, 2, 3, 5, 6, 7])
        np.testing.assert_array_equal(mask, [False, True, True, True, False, False, True, False])
        np.testing.assert_allclose(values[mask], [1, 3, 5, 13])

    def test_calendar_month_availability_adds_calendar_interval(self):
        r = record('m', 5)
        r['history_sampling'] = {'kind': 'calendar_month', 'step_months': 1}
        r['target_times'] = ['2020-01-31T00:00:00Z']
        self.assertEqual(self.g.outcome_available_at(r), '2020-02-29T00:00:00Z')

    def test_clock_equality_allowed_but_not_same_origin_or_test_donors(self):
        rows = [record('old', 3), record('unready', 7), record('tune', 3, split='TUNE'),
                record('other', 3, entity='other'), record('q', 8)]
        np.testing.assert_array_equal(self.g.candidate_indices(rows, 4, [1, 9, 9, 9, 9], 3), [0, -1, -1])
        self.assertEqual(self.g.outcome_available_at(rows[0]), '2020-01-05T00:00:00Z')
        rows[1]['target_times'] = ['2020-01-07T00:00:00Z']
        np.testing.assert_array_equal(self.g.candidate_indices(rows, 4, [1, 9, 9, 9, 9], 3), [1, 0, -1])

    def test_source_clock_and_storm_exclusion(self):
        rows = [record('same', 3, family='NHC', entity='a'),
                record('prior', 3, family='NHC', entity='b'),
                record('q', 8, family='NHC', entity='a')]
        rows[1]['request']['texts'] = [{'available_at': '2020-01-09T00:00:00Z'}]
        np.testing.assert_array_equal(self.g.candidate_indices(rows, 2, [9, 8, 7], 2), [-1, -1])
        rows[1]['request']['texts'] = []
        np.testing.assert_array_equal(self.g.candidate_indices(rows, 2, [9, 8, 7], 2), [1, -1])

    def test_prefix_preserves_ties_and_ignores_tune(self):
        rows = [record('a', 3), record('b', 3), record('c', 8), record('d', 9),
                record('t', 10, split='TUNE')]
        selected = self.g.prefix_split(rows, .2)
        self.assertEqual(selected, [0, 1])

    def test_rejects_nonfinite_or_nonmonotonic_geometry(self):
        for hours in ([1, 1], [2, 1], [1, float('nan')]):
            with self.assertRaises(ValueError):
                self.g.align_curve(hours, [1, 2], [True, True], [1])
        with self.assertRaises(ValueError):
            self.g.align_curve([1], [float('nan')], [True], [1])
