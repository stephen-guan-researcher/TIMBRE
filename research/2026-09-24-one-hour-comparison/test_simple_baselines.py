import importlib.util
from pathlib import Path
import unittest


class SimpleBaselineTests(unittest.TestCase):
    def module(self):
        path = Path(__file__).with_name('evaluate_simple_baselines.py')
        self.assertTrue(path.exists(), 'simple baseline evaluator is missing')
        spec = importlib.util.spec_from_file_location('simple_baselines', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_mean_respects_missing_history(self):
        r = dict(context=[[2., 4., None]], context_mask=[[True, True, False]],
                 history_times=['2020-01-01T00:00:00Z', '2020-01-02T00:00:00Z', '2020-01-03T00:00:00Z'],
                 target_times=['2020-01-04T00:00:00Z'], family='BTC', variable_ids=['x'])
        points, _ = self.module().forecast(r, 'history_mean')
        self.assertEqual(points, [[3.]])

    def test_seasonal_forecast_uses_actual_target_clock(self):
        r = dict(context=[[10., 20., 30., 40.]], context_mask=[[True]*4],
                 history_times=['2020-05-01T00:00:00Z', '2020-05-02T00:00:00Z',
                                '2020-05-08T00:00:00Z', '2020-05-09T00:00:00Z'],
                 target_times=['2020-05-15T00:00:00Z', '2020-05-16T00:00:00Z'],
                 family='BTC', variable_ids=['x'])
        points, metadata = self.module().forecast(r, 'seasonal_naive')
        self.assertEqual(points, [[30., 40.]])
        self.assertEqual(metadata['fallback_points'], 0)


if __name__ == '__main__':
    unittest.main()
