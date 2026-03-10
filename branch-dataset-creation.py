from flask import Flask, request, jsonify, render_template_string
import numpy as np
from PIL import Image
import base64
import io
import os

app = Flask(__name__)

DATA_DIR = "dataset"

for i in range(4):
    os.makedirs(os.path.join(DATA_DIR,str(i)),exist_ok=True)

HTML = """

<!DOCTYPE html>
<html>

<head>

<title>Dataset Tool</title>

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

<h2>Draw a 64x64 Image</h2>

<canvas id="canvas" width="64" height="64"></canvas><br>

<button onclick="clearCanvas()">Clear</button>

<br><br>

<button onclick="submitImage(1)">Branch</button>
<button onclick="submitImage(2)">Tree</button>
<button onclick="submitImage(3)">Leaf</button>
<button onclick="submitImage(0)">Nothing</button>

<p id="status"></p>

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

}

function submitImage(label){

const data=canvas.toDataURL("image/png")

fetch("/submit",{
method:"POST",
headers:{"Content-Type":"application/json"},
body:JSON.stringify({image:data,label:label})
})
.then(r=>r.json())
.then(d=>{

document.getElementById("status").innerText=d.message
clearCanvas()

})

}

</script>

</body>

</html>

"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/submit",methods=["POST"])
def submit():

    data=request.json
    image_data=data["image"].split(",")[1]
    label=data["label"]

    img_bytes=base64.b64decode(image_data)
    img=Image.open(io.BytesIO(img_bytes)).convert("L")

    arr=np.array(img)
    arr=(arr<128).astype(np.uint8)

    label_dir=os.path.join(DATA_DIR,str(label))

    idx=len(os.listdir(label_dir))

    path=os.path.join(label_dir,f"{idx}.npy")

    np.save(path,arr)

    return jsonify({"message":f"Saved example #{idx} for class {label}"})

if __name__=="__main__":
    app.run(debug=True)