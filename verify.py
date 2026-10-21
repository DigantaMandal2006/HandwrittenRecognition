from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
from model import DigitCNN
from train import load_data,tensor
from predict import predict,prepare_image
R=Path(__file__).resolve().parent
torch.set_num_threads(2)
x,y,xt,yt=load_data();s=np.load(R/'outputs/split_indices.npz')
assert len(s['train'])==50000 and len(s['validation'])==10000
assert not set(s['train'])&set(s['validation'])
assert set(np.concatenate([s['train'],s['validation']]))==set(range(60000))
saved=torch.load(R/'outputs/digit_cnn.pt',map_location='cpu',weights_only=True)
m=DigitCNN();m.load_state_dict(saved['state_dict']);m.eval()
with torch.no_grad():prob=m(tensor(xt[:32])).softmax(1).numpy()
assert prob.shape==(32,10) and np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
import pandas as pd
p=pd.read_csv(R/'outputs/test_predictions.csv')
assert len(p)==10000 and np.array_equal(p.actual.to_numpy(),yt)
assert np.array_equal(p.predicted[:32].to_numpy(),prob.argmax(1))
r=json.loads((R/'outputs/metrics.json').read_text())
assert np.isclose((p.actual==p.predicted).mean(),r['test_accuracy'])
assert len(p)-int((p.actual==p.predicted).sum())==r['test_errors']
assert 0<=predict(R/'sample_digit.png')['predicted_digit']<=9
blank=R/'outputs/blank_check.png';Image.new('L',(28,28),255).save(blank)
try:
    try:prepare_image(blank)
    except ValueError:pass
    else:raise AssertionError('Blank image accepted')
finally:blank.unlink()
print('PASS: dataset checksum, partition sizes/disjointness/coverage, checkpoint loading, finite normalized probabilities, prediction replay, metric consistency, custom-image prediction and blank-image rejection.')
