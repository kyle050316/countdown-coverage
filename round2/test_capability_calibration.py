import unittest
from capability_calibration import score_countdown, score_gsm, messages, numeric


class CalibrationTest(unittest.TestCase):
    def test_final_answer_only(self):
        row={'nums':[3,6,7,9],'target':44}
        self.assertTrue(score_countdown(r'Failed trial 6*9-(7-3). Final: \boxed{6*9-7-3}',row,'boxed_cot')['correct'])
        self.assertFalse(score_countdown(r'6*9-7-3=44. Final: \boxed{6*9-(7-3)}',row,'boxed_cot')['correct'])
        self.assertFalse(score_countdown(r'\boxed{44}',row,'boxed_cot')['correct'])

    def test_normalization_does_not_repair_operators(self):
        self.assertFalse(score_countdown(r'\boxed{2**3+1+1+1}',{'nums':[23,1,1,1],'target':26},'boxed_cot')['correct'])
        self.assertTrue(score_countdown(r'\boxed{6\times9-7-3}',{'nums':[3,6,7,9],'target':44},'boxed_cot')['correct'])

    def test_numeric_answers(self):
        row={'answer':'Reasoning. #### 1200'}
        self.assertTrue(score_gsm(r'\boxed{1,200\text{ dollars}}',row)['correct'])
        self.assertFalse(score_gsm(r'Trial 1200. Final: \boxed{1199}',row)['correct'])
        self.assertTrue(score_gsm('The answer is 1,200.',row)['correct'])
        self.assertEqual(numeric(r'\frac{6}{2}'),3)

    def test_matched_format(self):
        row={'nums':[3,6,7,9],'target':44}
        for mode in ['boxed_direct','boxed_cot','boxed_search']:
            p=messages(row,mode)
            self.assertEqual(p[0],{'role':'system','content':'You are a helpful assistant.'})
            self.assertIn('exactly one \\boxed{}',p[-1]['content'])


if __name__=='__main__':unittest.main()
