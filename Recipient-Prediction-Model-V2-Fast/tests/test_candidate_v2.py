"""Small deterministic checks, executable with unittest or pytest."""
import unittest
from datetime import date
from types import SimpleNamespace
import pandas as pd
from seva_model.candidate_v2 import released_unemployment, first_observed_growth, rate_for

class CandidateV2Tests(unittest.TestCase):
    def test_release_buffer_strict(self):
        d=pd.DataFrame({'month':pd.to_datetime(['2026-09-01','2026-10-01']), 'unemployment_release':pd.to_datetime(['2026-10-01','2026-11-01']), 'unemployment':[.04,.05]})
        self.assertEqual(released_unemployment(d,date(2026,12,1))[0], .04)
        self.assertEqual(released_unemployment(d,date(2026,12,2))[0], .05)
    def test_first_observed_growth_bound(self):
        h=pd.DataFrame([{'date':date(2025,1,11),'position':1,'new_recipients':50,'first_seen90':100}, {'date':date(2026,1,1),'position':2,'new_recipients':90,'first_seen90':100}])
        r=SimpleNamespace(date=date(2026,1,10),position=1,first_seen90=400)
        adjusted,base,factor=first_observed_growth(h,r)
        self.assertEqual(base,50);self.assertAlmostEqual(factor,1.5**.5);self.assertAlmostEqual(adjusted,50*1.5**.5)
    def test_sparse_state_fallback(self):
        h=pd.DataFrame([{'state':'consistent','drive_position':1,'event':'ordinary','date':date(2025,1,1),'attended':20,'eligible':50,'rate':.4}])
        self.assertAlmostEqual(rate_for(h,'unseen',1,'ordinary'),.4)
        self.assertAlmostEqual(rate_for(h,'consistent',1,'ordinary'),.4)
if __name__=='__main__':unittest.main()
