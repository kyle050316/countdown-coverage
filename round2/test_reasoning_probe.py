import unittest
from reasoning_probe import score, prompt


class SubmittedAnswerTest(unittest.TestCase):
    def setUp(self):
        self.row = {'nums': [3, 6, 7, 9], 'target': 44}

    def test_correct_final_after_failed_trial(self):
        self.assertTrue(score('Try 6*9-(7-3)=50. Revise. <answer>6*9-7-3</answer>', self.row, 'reasoning')[0])

    def test_correct_trial_does_not_rescue_wrong_final(self):
        self.assertFalse(score('6*9-7-3 is 44. <answer>6*9-(7-3)</answer>', self.row, 'reasoning')[0])

    def test_duplicate_submission_rejected(self):
        self.assertFalse(score('<answer>6*9-7-3</answer><answer>6*9-7-3</answer>', self.row, 'reasoning')[0])

    def test_number_and_equation_constraints(self):
        self.assertFalse(score('<answer>44</answer>', self.row, 'reasoning')[0])
        self.assertFalse(score('<answer>6*9-7-3=44</answer>', self.row, 'reasoning')[0])

    def test_reasoning_prompt_allows_work(self):
        text = prompt(self.row, 'reasoning')[0]['content']
        self.assertIn('step by step', text)
        self.assertNotIn('No explanation', text)


if __name__ == '__main__':
    unittest.main()
