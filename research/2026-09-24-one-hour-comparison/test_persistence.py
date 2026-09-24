import importlib.util
from pathlib import Path
import unittest


class PersistenceTests(unittest.TestCase):
    def test_masked_tail_and_future_labels_cannot_change_the_prediction(self):
        path = Path(__file__).with_name('evaluate_persistence.py')
        self.assertTrue(path.exists(), 'persistence evaluation is missing')
        spec = importlib.util.spec_from_file_location('persistence', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        record = dict(context=[[2., 5., None]], context_mask=[[True, True, False]],
                      target_times=['t1', 't2'], variable_ids=['x'], future_values=[999, 999])
        a = module.predict(record, [.1, .5, .9])
        record['future_values'] = [-999, -999]
        self.assertEqual(a, module.predict(record, [.1, .5, .9]))
        self.assertEqual(a, [[[5., 5.], [5., 5.], [5., 5.]]])
        record['context_mask'] = [[False, False, False]]
        with self.assertRaises(ValueError):
            module.predict(record, [.1, .5, .9])


if __name__ == '__main__':
    unittest.main()
