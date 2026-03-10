import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

DATASET_DIR="dataset"

def augment(img):

    imgs=[]

    imgs.append(img)

    imgs.append(np.rot90(img,1))
    imgs.append(np.rot90(img,2))
    imgs.append(np.rot90(img,3))

    imgs.append(np.fliplr(img))
    imgs.append(np.flipud(img))

    imgs.append(np.roll(img,1,axis=0))
    imgs.append(np.roll(img,-1,axis=0))
    imgs.append(np.roll(img,1,axis=1))
    imgs.append(np.roll(img,-1,axis=1))

    return imgs


X=[]
y=[]

for label in ["0","1","2","3"]:

    folder=os.path.join(DATASET_DIR,label)

    if not os.path.exists(folder):
        continue

    for f in os.listdir(folder):

        arr=np.load(os.path.join(folder,f))

        augmented=augment(arr)

        for img in augmented:
            X.append(img)
            y.append(int(label))

X=np.array(X)
y=np.array(y)

print("Dataset size:",len(X))

X=torch.tensor(X,dtype=torch.float32).unsqueeze(1)
y=torch.tensor(y,dtype=torch.long)


class PlantNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.net=nn.Sequential(

            nn.Conv2d(1,8,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(8,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(16*16*16,64),
            nn.ReLU(),

            nn.Linear(64,4)

        )

    def forward(self,x):
        return self.net(x)


model=PlantNet()

criterion=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)

EPOCHS=20

for epoch in range(EPOCHS):

    optimizer.zero_grad()

    outputs=model(X)

    loss=criterion(outputs,y)

    loss.backward()

    optimizer.step()

    pred=outputs.argmax(dim=1)
    acc=(pred==y).float().mean()

    print(f"epoch {epoch+1}/{EPOCHS} loss={loss.item():.4f} acc={acc.item():.4f}")

torch.save(model.state_dict(),"plant_model.pt")

print("Model saved to plant_model.pt")