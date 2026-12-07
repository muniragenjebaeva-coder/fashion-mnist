import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32*7*7,128), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(128,10)
        )
    def forward(self,x): return self.net(x)

def load_csv(path):
    df = pd.read_csv(path)
    x = df.iloc[:,1:].to_numpy(np.float32).reshape(-1,1,28,28)/255.0
    y = df.iloc[:,0].to_numpy(np.int64)
    return x,y

def evaluate(model, loader, loss_fn, device):
    model.eval(); losses=0; correct=0; count=0; pred=[]; truth=[]
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device); logits=model(x)
            losses += loss_fn(logits,y).item()*len(y)
            p=logits.argmax(1); correct += (p==y).sum().item(); count += len(y)
            pred.extend(p.cpu().numpy()); truth.extend(y.cpu().numpy())
    return losses/count, correct/count, np.array(truth), np.array(pred)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--train", required=True); parser.add_argument("--test", required=True)
    parser.add_argument("--epochs", type=int, default=6); args=parser.parse_args()
    torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x,y=load_csv(args.train); xt,yt=load_csv(args.test)
    xa,xv,ya,yv=train_test_split(x,y,test_size=.1,random_state=42,stratify=y)
    def loader(a,b,shuffle=False):
        return DataLoader(TensorDataset(torch.from_numpy(a),torch.from_numpy(b)),batch_size=512,shuffle=shuffle)
    train_loader=loader(xa,ya,True); val_loader=loader(xv,yv); test_loader=loader(xt,yt)
    model=FashionCNN().to(device); loss_fn=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    history={"train_loss":[],"val_loss":[],"train_accuracy":[],"val_accuracy":[]}
    best=0; best_state=None
    for epoch in range(args.epochs):
        model.train(); total=correct=count=0
        for a,b in train_loader:
            a,b=a.to(device),b.to(device); optimizer.zero_grad()
            logits=model(a); loss=loss_fn(logits,b); loss.backward(); optimizer.step()
            total+=loss.item()*len(b); correct+=(logits.argmax(1)==b).sum().item(); count+=len(b)
        vl,va,_,_=evaluate(model,val_loader,loss_fn,device)
        history["train_loss"].append(total/count); history["train_accuracy"].append(correct/count)
        history["val_loss"].append(vl); history["val_accuracy"].append(va)
        print(f"Epoch {epoch+1}/{args.epochs}: train_acc={correct/count:.4f}, val_acc={va:.4f}")
        if va>best: best=va; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.to(device)
    tl,ta,truth,pred=evaluate(model,test_loader,loss_fn,device)
    precision,recall,f1,_=precision_recall_fscore_support(truth,pred,average="weighted",zero_division=0)
    out=Path(__file__).resolve().parent/"model"; out.mkdir(exist_ok=True)
    torch.save(model.cpu().state_dict(),out/"fashion_cnn.pth")
    metrics={"test_loss":tl,"test_accuracy":ta,"precision":precision,"recall":recall,
             "f1_score":f1,"best_val_accuracy":best,"history":history,
             "confusion_matrix":confusion_matrix(truth,pred).tolist()}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps({k:v for k,v in metrics.items() if k not in ("history","confusion_matrix")},indent=2))
if __name__=="__main__": main()
