from flask import Flask,request,jsonify,render_template_string
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import base64
import io

app=Flask(__name__)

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
model.load_state_dict(torch.load("plant_model.pt",map_location="cpu"))
model.eval()

labels=["Nothing","Branch 🌿","Tree 🌳","Leaf 🍃"]

HTML="""

<!DOCTYPE html>
<html>

<head>

<title>Plant Detector</title>

<style>

body{
font-family:Arial;
text-align:center;
}

canvas{
border:1px solid black;
image-rendering:pixelated;
width:512px;
height:512px;
}

button{
padding:10px 20px;
margin:10px;
font-size:16px;
}

</style>

</head>

<body>

<h2>Draw Something</h2>

<canvas id="canvas" width="64" height="64"></canvas><br>

<button onclick="clearCanvas()">Clear</button>
<button onclick="predict()">Predict</button>

<h3 id="result"></h3>

<script>

const canvas=document.getElementById("canvas")
const ctx=canvas.getContext("2d")

ctx.fillStyle="white"
ctx.fillRect(0,0,64,64)

let drawing=false

canvas.addEventListener("mousedown",()=>drawing=true)
canvas.addEventListener("mouseup",()=>drawing=false)
canvas.addEventListener("mouseleave",()=>drawing=false)

canvas.addEventListener("mousemove",draw)

function draw(e){

if(!drawing) return

const rect=canvas.getBoundingClientRect()

const x=Math.floor((e.clientX-rect.left)/rect.width*64)
const y=Math.floor((e.clientY-rect.top)/rect.height*64)

ctx.fillStyle="black"
ctx.fillRect(x,y,1,1)

}

function clearCanvas(){

ctx.fillStyle="white"
ctx.fillRect(0,0,64,64)
document.getElementById("result").innerText=""

}

function predict(){

const data=canvas.toDataURL("image/png")

fetch("/predict",{
method:"POST",
headers:{"Content-Type":"application/json"},
body:JSON.stringify({image:data})
})
.then(r=>r.json())
.then(d=>{

document.getElementById("result").innerText=d.result

})

}

</script>

</body>

</html>

"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/predict",methods=["POST"])
def predict():

    data=request.json

    image_data=data["image"].split(",")[1]

    img_bytes=base64.b64decode(image_data)

    img=Image.open(io.BytesIO(img_bytes)).convert("L")

    arr=np.array(img)
    arr=(arr<128).astype(np.float32)

    tensor=torch.tensor(arr).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():

        out=model(tensor)
        pred=torch.argmax(out).item()

    return jsonify({"result":labels[pred]})

if __name__=="__main__":
    app.run(debug=True)