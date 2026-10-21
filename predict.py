"""Predict one centered handwritten digit from an image."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from PIL import Image,ImageOps
from model import DigitCNN
ROOT=Path(__file__).resolve().parent

def prepare_image(path):
    image=ImageOps.exif_transpose(Image.open(path)).convert('L')
    # MNIST convention: light stroke, dark background. Infer polarity from border.
    a=np.array(image)
    border=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    if np.median(border)>127:image=ImageOps.invert(image)
    a=np.array(image);mask=a>max(20,float(a.max())*.2)
    if not mask.any():raise ValueError('Image is blank; draw one digit.')
    yy,xx=np.where(mask);image=image.crop((int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)))
    image.thumbnail((20,20),Image.Resampling.LANCZOS)
    canvas=Image.new('L',(28,28),0);canvas.paste(image,((28-image.width)//2,(28-image.height)//2))
    return torch.from_numpy(np.array(canvas,dtype='float32')/255).unsqueeze(0).unsqueeze(0)

def predict(path):
    torch.set_num_threads(2)
    saved=torch.load(ROOT/'outputs/digit_cnn.pt',map_location='cpu',weights_only=True)
    model=DigitCNN();model.load_state_dict(saved['state_dict']);model.eval()
    with torch.no_grad():p=model(prepare_image(path)).softmax(1).numpy()[0]
    return {'predicted_digit':int(p.argmax()),'model_probability':float(p.max()),'probabilities':p.tolist()}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('image');args=parser.parse_args()
    print(json.dumps(predict(args.image),indent=2))
