"""CPU contract tests; real GPU smoke is run via E13 CLI."""
import sys
import unittest
import tempfile
import zipfile
import hashlib
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'/'scripts'))
import e13_common as c
import e13_report as r

class E13Tests(unittest.TestCase):
    def test_job_coverage(self):
        zero=list(c.jobs('zero')); few=list(c.jobs('few'))
        self.assertEqual(len(zero),80)
        self.assertEqual(len(few),60)
        self.assertEqual(len({c.key(j) for j in zero+few}),140)
        self.assertEqual({j['part'] for j in few},{1,5,9,13,17})
        self.assertTrue(all(j['fold']==c.C['fewshot_fold'] for j in few))
    def test_color_mapping_and_padding(self):
        rgb=np.array([[[0,0,0],[0,255,0],[255,0,0],[255,0,0]]],dtype=np.uint8)
        imap=np.array([[0,10000,2,2]],dtype=np.uint16)
        mask=np.array([[0,0,0,255]],dtype=np.uint8)
        np.testing.assert_array_equal(c.color_target(rgb,imap,mask),[[0,1,2,-1]])
        with self.assertRaises(ValueError):
            c.color_target(rgb,np.array([[0,1,2,2]]),mask)
        rgb[0,0]=[1,1,1]
        with self.assertRaises(ValueError):
            c.color_target(rgb,imap,mask)
    def test_nested_historical_sampling(self):
        for seed in c.C['seeds']:
            locked=[tuple(x[:2]) for x in c.C['historical_tiles'][str(seed)]]
            pool=locked+[('000',f'frame{i:04}') for i in range(500,520)]
            self.assertEqual(c.pick(pool,seed,5),locked)
            self.assertEqual(c.pick(pool,seed,1),locked[:1])
            self.assertEqual(c.pick(pool,seed,10)[:5],locked)
            self.assertEqual(c.pick(pool,seed,10),c.pick(pool[::-1],seed,10))
            with self.assertRaises(ValueError): c.pick(pool[1:],seed,5)
    def test_metrics(self):
        cm=np.array([[8,1,1],[1,5,0],[2,0,2]])
        m=c.metrics(cm)
        self.assertAlmostEqual(m['IoU_weed'],40)
        self.assertAlmostEqual(m['WeedF1'],400/7)
        self.assertTrue(m['three_class_metrics_available'])
    def test_bootstrap(self):
        a=r.interval([1,1,1,1,1])
        self.assertEqual(a,dict(mean=1.,sd=0.,ci_low=1.,ci_high=1.))
        b=r.interval([-2,-1,0,1,2])
        self.assertAlmostEqual(b['ci_low'],-b['ci_high'])
        with self.assertRaises(ValueError): r.interval([1,2])
    def test_archive_sha(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.zip'
            member='runs/f1/lodo_2023-05-25/seed0/best_val.pth'
            with zipfile.ZipFile(p,'w') as z: z.writestr(member,b'test')
            self.assertIn((p,member),c.candidates(Path(td)))
            self.assertEqual(c.file_hash(p,member),hashlib.sha256(b'test').hexdigest())
    def test_locked_support(self):
        self.assertEqual(c.C['scene_support']['003'],[204,12000413,668227,343799])
        self.assertNotIn(c.C['validation'],c.C['adapt'])
        self.assertNotIn(c.C['test'],c.C['adapt'])
    def test_undefined_precision(self):
        m=c.metrics(np.array([[10,0,0],[2,0,0],[1,0,0]]))
        self.assertIsNone(m['WeedPrecision'])
        self.assertEqual(m['IoU_weed'],0)
    def test_complete_report(self):
        # Synthetic perfect predictions on audited aggregate support. Not model evidence.
        def fake_eval(scene):
            n,*gt=c.C['scene_support'][scene]
            cm=np.diag(gt)
            frames={f'{scene}/frame{i:04}':[[0]*3 for _ in range(3)] for i in range(n)}
            frames[next(iter(frames))]=cm.tolist()
            return dict(cm=cm.tolist(),frames=frames,metrics=c.metrics(cm))
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            for mode in ('zero','few'):
                for j in c.jobs(mode):
                    seed,k=j['seed'],j['budget']
                    pool=[tuple(x[:2]) for x in c.C['historical_tiles'][str(seed)]]+[
                        ('000',f'frame{i:04}') for i in range(500,520)]
                    info=dict(job=j,protocol=c.VERSION,data={s:s for s in c.SCENES} if k else {'003':'003'},
                              checkpoint='a'*64,flags='b'*64,tiles=[list(p) for p in c.pick(pool,seed,k)],
                              runtime=['synthetic','synthetic','cpu'])
                    adaptation=dict(steps=c.C['steps'],checkpoint_rule=c.C['checkpoint_rule'],
                                    loss=[0.1]*c.C['steps'],visits=[0]*c.C['steps'],
                                    label_counts=[[1,1,1]]*k,validation=fake_eval('002')) if k else {}
                    d=dict(info=info,adaptation=adaptation,test=fake_eval('003'))
                    d['sha256']=c.digest(d)
                    c.write(out/'runs'/(c.key(j)+'.json'),d)
            r.report(out)
            self.assertTrue((out/'report/E13_PASS.json').is_file())
            first=next((out/'runs').glob('*.json'))
            first.write_text('{}')
            with self.assertRaises((KeyError,ValueError)): r.load_runs(out)

    def test_digest(self):
        self.assertEqual(c.digest({'a':1,'b':2}),c.digest({'b':2,'a':1}))
        self.assertNotEqual(c.digest({'a':1}),c.digest({'a':2}))

if __name__=='__main__':
    unittest.main()
