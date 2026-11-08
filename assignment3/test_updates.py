"""Small exact examples checking the mathematical update semantics."""
import unittest
from model_based import ModelBasedAgent
from q_learning import QLearningAgent

class UpdateChecks(unittest.TestCase):
    def test_model_counts_and_terminal_reset(self):
        m=ModelBasedAgent(['B1','B2'],['w','g'])
        m.learn_model([[('B2','w',-10,'B1',True)], [('B1','g',2,'B2',False)]])
        self.assertEqual(m.get_transition('B2','w'),{'B1':1.,'B2':0.})
        self.assertEqual(m.get_reward('B2','w'),-10.)
        self.assertEqual(m.get_transition('B2','g'),{'B1':.5,'B2':.5})
        self.assertEqual(m.get_reward('B2','g'),0.)
        m.values={'B1':100.,'B2':10.}
        self.assertEqual(m.get_q_value('B2','w'),80.)
        self.assertAlmostEqual(m.get_q_value('B1','g'),11.)

    def test_synchronous_scan(self):
        m=ModelBasedAgent(['x','y'],['w'])
        m.learn_model([[('x','w',1,'y',False),('y','w',2,'x',False)]])
        m.run_value_iteration(max_iterations=1)
        self.assertEqual(m.values,{'x':1.,'y':2.})
        m.run_value_iteration(max_iterations=1)
        self.assertAlmostEqual(m.get_value('x'),2.8)
        self.assertAlmostEqual(m.get_value('y'),2.9)

    def test_q_terminal_and_order(self):
        q=QLearningAgent(['x','y'],['w','g'])
        self.assertEqual(q.get_policy('x'),'w')
        q.q_table['y']['w']=100.
        q.update('x','w',2,'y',True)
        self.assertEqual(q.get_q_value('x','w'),1.)
        q.update('x','g',2,'y',False)
        self.assertEqual(q.get_q_value('x','g'),46.)
        r=QLearningAgent(['x','y'],['w','g'])
        r.learn([[('x','w',2,'y',False),('y','w',4,'x',True)]])
        self.assertEqual(r.get_q_value('x','w'),1.)
        self.assertEqual(r.get_q_value('y','w'),2.)

    def test_model_relearning_resets_and_ties(self):
        m=ModelBasedAgent(['x','y'],['w','g'])
        m.learn_model([[('x','w',2,'y',False),('x','w',4,'x',True)]])
        self.assertEqual(m.get_reward('x','w'),3.)
        self.assertEqual(m.get_transition('x','w'),{'x':.5,'y':.5})
        m.run_value_iteration()
        m.learn_model([])
        self.assertEqual(m.values,{'x':0.,'y':0.})
        self.assertEqual(m.get_reward('x','w'),0.)
        self.assertEqual(m.visit_counts['x']['w'],0)
        self.assertEqual(m.get_policy('x'),'w')

    def test_nested_thinning_preserves_other_records(self):
        from sparse_experiment import nested_subsets
        rows=[('B8','w',i,'B9',False) for i in range(8)]
        rows += [('B9','g',i,'B8',False) for i in range(8)]
        rows += [('B3','w',1,'B3',False)]
        subsets=nested_subsets([rows],3)
        for fraction,sample in subsets.items():
            self.assertEqual(sum(t[0]=='B8' for t in sample[0]),int(8*fraction))
            self.assertEqual([t for t in sample[0] if t[0]=='B3'],[rows[-1]])
        self.assertEqual(subsets[1.0],[rows])

if __name__=='__main__':
    unittest.main()
