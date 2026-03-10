from flask import Flask, jsonify, render_template_string, request
import os
import numpy as np
import base64
import io
from PIL import Image

app = Flask(__name__)

DATASET_DIR = "dataset"

LABELS = {
    "0": "Nothing",
    "1": "Branch",
    "2": "Tree",
    "3": "Leaf"
}


def encode_image(arr):

    img = (arr * 255).astype(np.uint8)
    pil = Image.fromarray(img)

    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")

    encoded = base64.b64encode(buffer.getvalue()).decode()

    return "data:image/png;base64," + encoded


def load_dataset():

    data = []

    for label in LABELS:

        folder = os.path.join(DATASET_DIR, label)

        if not os.path.exists(folder):
            continue

        for f in os.listdir(folder):

            path = os.path.join(folder, f)

            arr = np.load(path)

            data.append({
                "file": f,
                "label": label,
                "image": encode_image(arr)
            })

    return data


HTML = """

<!DOCTYPE html>
<html>

<head>

<title>Dataset Grid Inspector</title>

<style>

body{
font-family:Arial;
text-align:center;
}

#grid{
display:grid;
grid-template-columns:repeat(auto-fill,80px);
gap:10px;
justify-content:center;
}

.cell{
border:2px solid transparent;
cursor:pointer;
}

.cell.selected{
border:2px solid red;
}

img{
width:64px;
height:64px;
image-rendering:pixelated;
}

button{
margin:5px;
padding:10px 20px;
font-size:16px;
}

button.active{
background-color:#4CAF50;
color:white;
}

</style>

</head>

<body>

<h2>Dataset Grid Inspector</h2>

<p id="info">No selection</p>

<div>

<button id="btn0" onclick="reclass(0)">Nothing</button>
<button id="btn1" onclick="reclass(1)">Branch</button>
<button id="btn2" onclick="reclass(2)">Tree</button>
<button id="btn3" onclick="reclass(3)">Leaf</button>
<button onclick="deleteImg()">Delete</button>

</div>

<br>

<div id="grid"></div>

<script>

let selected=null

function clearButtonHighlight(){

for(let i=0;i<4;i++)
document.getElementById("btn"+i).classList.remove("active")

}

function highlightButton(label){

clearButtonHighlight()

document.getElementById("btn"+label).classList.add("active")

}

function load(){

fetch("/data")
.then(r=>r.json())
.then(data=>{

const grid=document.getElementById("grid")

grid.innerHTML=""

data.forEach((item)=>{

const div=document.createElement("div")

div.className="cell"

const img=document.createElement("img")

img.src=item.image

div.appendChild(img)

div.onclick=()=>select(div,item)

grid.appendChild(div)

})

})

}

function select(div,item){

document.querySelectorAll(".cell").forEach(c=>c.classList.remove("selected"))

div.classList.add("selected")

selected=item

document.getElementById("info").innerText =
"Selected: "+item.file+" | Label "+item.label

highlightButton(item.label)

}

function reclass(label){

if(!selected) return

fetch("/reclass",{
method:"POST",
headers:{"Content-Type":"application/json"},
body:JSON.stringify({
file:selected.file,
oldLabel:selected.label,
newLabel:label
})
})
.then(()=>{

selected.label=String(label)
highlightButton(label)
load()

})

}

function deleteImg(){

if(!selected) return

fetch("/delete",{
method:"POST",
headers:{"Content-Type":"application/json"},
body:JSON.stringify(selected)
})
.then(()=>{

selected=null
clearButtonHighlight()
document.getElementById("info").innerText="No selection"
load()

})

}

load()

</script>

</body>

</html>

"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/data")
def data():
    return jsonify(load_dataset())


@app.route("/reclass", methods=["POST"])
def reclass():

    data = request.json

    old_path = os.path.join(DATASET_DIR, str(data["oldLabel"]), data["file"])
    new_path = os.path.join(DATASET_DIR, str(data["newLabel"]), data["file"])

    if os.path.exists(old_path):
        os.rename(old_path, new_path)

    return jsonify({"ok": True})


@app.route("/delete", methods=["POST"])
def delete():

    data = request.json

    path = os.path.join(DATASET_DIR, str(data["label"]), data["file"])

    if os.path.exists(path):
        os.remove(path)

    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True)