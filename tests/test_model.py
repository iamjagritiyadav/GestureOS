import unittest
import numpy as np
from gestureos.model import load_contract, preprocess, crop_bounds, Classifier
class ModelTests(unittest.TestCase):
    def test_metadata(self):
        cfg,labels=load_contract();self.assertEqual(len(labels),8);self.assertEqual(cfg["pixel_range"],[0,255])
    def test_bilinear_align_corners(self):
        im=np.array([[[0,10,20],[100,110,120]],[[200,210,220],[250,255,255]]],np.uint8)
        arr=preprocess(im,(0,0,1,1),3)
        np.testing.assert_allclose(arr[0,0,0],im[0,0])
        np.testing.assert_allclose(arr[0,-1,-1],im[-1,-1])
        np.testing.assert_allclose(arr[0,1,1],im.astype(float).mean((0,1)))
    def test_crop_clamp(self):
        pts=[(.02+(i%5)*.1,.02+(i//5)*.1) for i in range(21)]
        result=crop_bounds(pts);self.assertEqual(result[0],0);self.assertEqual(result[1],0)
    def test_real_export(self):
        c=Classifier()
        points=tuple((.3+i%5*.08,.2+i//5*.1) for i in range(21))
        label,confidence,p,_=c.predict(np.zeros((480,640,3),np.uint8),points)
        self.assertEqual(p.shape,(8,));self.assertAlmostEqual(float(p.sum()),1,places=4)
        self.assertIn(label,c.labels);self.assertEqual(confidence,float(p.max()))
if __name__=="__main__":unittest.main()
