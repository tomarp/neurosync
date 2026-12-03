import unittest
from analyze_aggregates import preference_bounds

class TestBounds(unittest.TestCase):
    def test_exact_enumeration(self):
        # Exhaustively enumerate every compatible 2x2 table for all margins n<=20.
        for n in range(1,21):
            for a in range(n+1):
                for b in range(n+1):
                    valid=[k for k in range(n+1) if min(k,a-k,b-k,n-a-b+k)>=0]
                    delta=[a+b-2*k for k in valid]
                    self.assertEqual(preference_bounds(n,a,b),dict(both_min=min(valid),both_max=max(valid),changed_min=min(delta),changed_max=max(delta)))
    def test_study(self):
        self.assertEqual(preference_bounds(40,25,26),dict(both_min=11,both_max=25,changed_min=1,changed_max=29))
    def test_invalid(self):
        with self.assertRaises(ValueError): preference_bounds(40,41,26)

if __name__ == '__main__': unittest.main()
