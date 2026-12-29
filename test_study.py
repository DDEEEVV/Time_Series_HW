import unittest
import study


class StudyTests(unittest.TestCase):
    def test_report(self):
        import report
        rows = study.analyze()
        report.validate(rows)
        self.assertGreater(len(rows), 0)

    def test_signed_correlation(self):
        self.assertEqual(study.metrics(-.5),[-.5,25])
