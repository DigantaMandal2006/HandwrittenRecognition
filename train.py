"""Train on MNIST; select epoch by validation loss; evaluate official test once."""
from pathlib import Path
import argparse, copy, hashlib, json, random, urllib.request
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from model import DigitCNN
ROOT=Path(__file__).resolve().parent
URL='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
SHA='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'

def load_data():
    path=ROOT/'data/mnist.npz';path.parent.mkdir(exist_ok=True)
    if not path.exists():urllib.request.urlretrieve(URL,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('MNIST checksum mismatch')
    with np.load(path,allow_pickle=False) as d:return tuple(d[k] for k in ['x_train','y_train','x_test','y_test'])

def tensor(x):return torch.from_numpy(x.astype('float32')/255).unsqueeze(1)

def evaluate(model,loader):
    model.eval();total=0;allp=[];ally=[]
    with torch.no_grad():
        for x,y in loader:
            logits=model(x);total+=nn.functional.cross_entropy(logits,y,reduction='sum').item();allp.append(logits.softmax(1).numpy());ally.append(y.numpy())
    return total/len(loader.dataset),np.concatenate(ally),np.concatenate(allp)

def main(epochs=5):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    x,y,xt,yt=load_data()
    assert x.shape==(60000,28,28) and xt.shape==(10000,28,28)
    tr,va=train_test_split(np.arange(len(x)),test_size=10000,stratify=y,random_state=42)
    assert not set(tr)&set(va)
    np.savez_compressed(out/'split_indices.npz',train=tr,validation=va)
    def loader(a,b,shuffle=False):return DataLoader(TensorDataset(tensor(a),torch.tensor(b,dtype=torch.long)),batch_size=256,shuffle=shuffle)
    training=loader(x[tr],y[tr],True);validation=loader(x[va],y[va]);testing=loader(xt,yt)
    model=DigitCNN();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    history=[];best=float('inf');state=None;best_epoch=0
    for epoch in range(1,epochs+1):
        model.train();loss_sum=0;correct=0
        for xb,yb in training:
            optimizer.zero_grad();logits=model(xb);loss=nn.functional.cross_entropy(logits,yb);loss.backward();optimizer.step();loss_sum+=loss.item()*len(yb);correct+=(logits.argmax(1)==yb).sum().item()
        vl,vy,vp=evaluate(model,validation)
        row={'epoch':epoch,'train_loss':loss_sum/len(tr),'train_accuracy':correct/len(tr),'validation_loss':vl,'validation_accuracy':accuracy_score(vy,vp.argmax(1))};history.append(row);print(row,flush=True)
        if vl<best:best=vl;state=copy.deepcopy(model.state_dict());best_epoch=epoch
    model.load_state_dict(state)
    loss,actual,probs=evaluate(model,testing);pred=probs.argmax(1)
    precision,recall,f1,_=precision_recall_fscore_support(actual,pred,average='macro',zero_division=0)
    metrics={'test_accuracy':accuracy_score(actual,pred),'precision_macro':precision,'recall_macro':recall,'f1_macro':f1,'test_loss':loss,'test_errors':int((actual!=pred).sum()),'test_images':len(yt),'train_images':len(tr),'validation_images':len(va),'selected_epoch':best_epoch,'selection':'minimum validation loss; official test used only after epoch selection','seed':42,'torch_version':torch.__version__}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'history.json').write_text(json.dumps(history,indent=2));(out/'classification_report.json').write_text(json.dumps(classification_report(actual,pred,output_dict=True,zero_division=0),indent=2))
    torch.save({'state_dict':state,'classes':list(range(10)),'input_shape':[1,28,28],'normalization':'pixel / 255','selected_epoch':best_epoch},out/'digit_cnn.pt')
    import pandas as pd
    pd.DataFrame({'actual':actual,'predicted':pred,**{f'prob_{i}':probs[:,i] for i in range(10)}}).to_csv(out/'test_predictions.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,7));ConfusionMatrixDisplay(confusion_matrix(actual,pred)).plot(ax=ax,cmap='Blues',colorbar=False);plt.tight_layout();plt.savefig(out/'confusion_matrix.png',dpi=140);plt.close()
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ['train','validation']:
        axes[0].plot([h['epoch'] for h in history],[h[name+'_loss'] for h in history],label=name);axes[1].plot([h['epoch'] for h in history],[h[name+'_accuracy'] for h in history],label=name)
    for ax,title in zip(axes,['Loss','Accuracy']):ax.set_title(title);ax.set_xlabel('Epoch');ax.legend()
    plt.tight_layout();plt.savefig(out/'training_history.png',dpi=140);plt.close()
    fig,axes=plt.subplots(3,5,figsize=(10,6))
    for ax,i in zip(axes.flat,range(15)):
        ax.imshow(xt[i],cmap='gray');ax.set_title(f'True {actual[i]} | Pred {pred[i]}');ax.axis('off')
    plt.tight_layout();plt.savefig(out/'sample_predictions.png',dpi=140);plt.close()
    errors=np.flatnonzero(actual!=pred);fig,axes=plt.subplots(2,5,figsize=(10,4))
    for ax,i in zip(axes.flat,errors[:10]):ax.imshow(xt[i],cmap='gray');ax.set_title(f'True {actual[i]} | Pred {pred[i]}');ax.axis('off')
    plt.tight_layout();plt.savefig(out/'misclassified_examples.png',dpi=140);plt.close()
    Image.fromarray(xt[0]).save(ROOT/'sample_digit.png')
    print(json.dumps(metrics,indent=2),flush=True)
    return metrics
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=5);args=p.parse_args()
    if args.epochs<1:p.error('epochs must be positive')
    main(args.epochs)
