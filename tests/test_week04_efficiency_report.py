import unittest

from coursework.week04.efficiency_report import outside_local_fraction


class NestedIntervalTest(unittest.TestCase):
    def test_serial_fraction_is_computed_before_taking_quantile(self):
        # A ratio of separate medians gives 91%; the median per-request fraction is 50%.
        values = [(100, 90)] * 9 + [(1000, 10)] * 9 + [(1000, 500)] * 2
        rows = [{"case": "fixture", "path": "serial", "wall_ns": wall,
                 "workers": [{"kernel_ns": local}]} for wall, local in values]
        self.assertEqual(outside_local_fraction(rows, "fixture"), .5)
        rows[0]["workers"][0]["kernel_ns"] = 101
        with self.assertRaisesRegex(ValueError, "outside request wall"):
            outside_local_fraction(rows, "fixture")


if __name__ == "__main__":
    unittest.main()
