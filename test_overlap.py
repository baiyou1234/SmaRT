import unittest
import torch
import metrics

def logits_from_labels(labels):
    return torch.nn.functional.one_hot(labels.long(),num_classes=4).permute(0,4,1,2,3).float()

class TestCaseWiseOverlap(unittest.TestCase):
    def test_batch_iou_matches_individual_cases(self):
        target=torch.zeros((4,1,1,1000),dtype=torch.long)
        prediction=torch.zeros_like(target)
        target[0:2]=3;prediction[0:2]=3
        target[2:,0,0,0]=3
        output=logits_from_labels(prediction)
        for region,(actual,expected) in enumerate(zip(metrics.IoU(output,target),[sum(float(metrics.IoU(output[i:i+1],target[i:i+1])[j]) for i in range(4))/4 for j in range(3)])):
            self.assertAlmostEqual(float(actual),expected,places=6,msg=f'region {region} should weight cases equally')

    def test_empty_and_missed_masks(self):
        y=torch.tensor([[[[0,0]]],[[[3,0]]],[[[0,0]]],[[[3,0]]]])
        p=torch.tensor([[[[0,0]]],[[[0,0]]],[[[3,0]]],[[[3,0]]]])
        out=logits_from_labels(p)
        dice=[float(x) for x in metrics.cal_dice(out,y)]
        iou=[float(x) for x in metrics.IoU(out,y)]
        for v in dice+iou:self.assertAlmostEqual(v,0.5,places=6)

    def test_casewise_outputs_are_aligned_and_bounded(self):
        y=torch.tensor([[[[0,3,1,2]]],[[[0,0,0,0]]]])
        p=torch.tensor([[[[0,3,2,2]]],[[[0,0,0,0]]]])
        d,j=metrics.overlap_per_case(logits_from_labels(p),y)
        self.assertEqual(tuple(d.shape),(2,3));self.assertEqual(tuple(j.shape),(2,3))
        self.assertTrue(torch.all(d>=j));self.assertTrue(torch.all((d>=0)&(d<=1)))
        self.assertTrue(torch.all((j>=0)&(j<=1)))
        self.assertTrue(torch.all(d[1]==1));self.assertTrue(torch.all(j[1]==1))

    def test_weighted_batch_average_matches_per_case_average(self):
        y=torch.tensor([[[[0,3,0]]],[[[3,3,0]]],[[[0,0,0]]],[[[3,0,0]]],[[[0,3,3]]]])
        p=torch.tensor([[[[0,3,0]]],[[[3,0,0]]],[[[0,0,0]]],[[[0,0,0]]],[[[0,3,0]]]])
        out=logits_from_labels(p)
        d,j=metrics.overlap_per_case(out,y)
        for scores,fn in [(d,metrics.cal_dice),(j,metrics.IoU)]:
            x=torch.tensor(fn(out[:4],y[:4]),dtype=torch.float64)
            z=torch.tensor(fn(out[4:],y[4:]),dtype=torch.float64)
            self.assertTrue(torch.allclose((4*x+z)/5,scores.mean(0),atol=1e-10))

    def test_previous_sensitivity_fix_still_works(self):
        import math
        self.assertEqual(metrics.sensitivity(torch.tensor([0,0]),torch.tensor([1,0])),0.0)
        self.assertEqual(metrics.sensitivity(torch.tensor([1,0]),torch.tensor([1,0])),1.0)
        self.assertTrue(math.isnan(metrics.sensitivity(torch.tensor([0,0]),torch.tensor([0,0]))))

if __name__=='__main__':unittest.main()
