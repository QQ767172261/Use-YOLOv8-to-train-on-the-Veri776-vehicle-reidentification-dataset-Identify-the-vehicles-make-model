使用YOLOv8在Veri-776车辆重识别数据集上进行训练 通过训练的权重推理识别检测 车辆的品牌、型号、车牌、颜色、年份、时空关系
@[toc]

**数据集描述：**

Veri-776车辆重识别数据集
训练集37778测试集11579
由776辆汽车的50000张图像组成，其中每个ID由2~18个样本组成，对车辆的品牌、型号、车牌、颜色、年份、时空关系等都进行了标注。每张图像分辨率为1920*1080。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/64a26e04592544cdbdb9c1c740f7197f.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3c248e57adba4aab8da8248194bb5cff.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e5c4887e18a6445f811703aaa4a1269a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7fc1346ca0754ed3b66f5872e95d64c6.png)
YOLOv8 对 Veri-776 车辆重识别数据集进行训练、推理和评估，我们需要完成一系列步骤，包括安装必要的软件、配置环境、准备数据以及编写训练、推理和评估代码。以下是详细的指南：

### 1. 安装 CUDA 驱动

确保你的系统已经安装了适合你 GPU 的最新版本的 NVIDIA CUDA 驱动程序。你可以从 [NVIDIA官网](https://developer.nvidia.com/cuda-downloads) 下载并安装。

### 2. 安装 Anaconda

下载并安装最新版本的 [Anaconda](https://www.anaconda.com/products/distribution)，这是一个开源的Python和R语言的发行版，用于大规模数据处理、预测分析和科学计算。

### 3. 创建 Python 虚拟环境

打开终端或命令提示符，创建一个新的虚拟环境，并激活它：

```bash
conda create -n yolov8_veri python=3.8 -y
conda activate yolov8_veri
```

### 4. 安装必要的依赖项

在激活的虚拟环境中安装 PyTorch 和其他必要的库：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
pip install ultralytics opencv-python matplotlib tqdm
```

注意：根据你的CUDA版本调整PyTorch的安装链接。

### 5. 准备数据

已经有Veri-776数据集，你需要将其组织为YOLOv8可接受的格式。通常需要将图像文件放置在一个文件夹中，并创建一个与之对应的标签文件夹，其中包含每个图像的标注信息（如车辆边界框和类别ID）。

### 6. 使用官方预训练模型

首先，确保你已经克隆了 YOLOv8 的仓库到本地：

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
```

加载官方提供的预训练模型：

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 或者选择其他尺寸的预训练模型
```

### 7. 训练模型

创建一个 `train.py` 文件来定义训练过程：

```python
from ultralytics import YOLO

def train_yolo():
    model = YOLO('yolov8n.yaml')  # 如果要从头开始训练，可以指定yaml配置文件
    results = model.train(data='path/to/veri776/data.yaml', epochs=100, imgsz=640)
    
if __name__ == '__main__':
    train_yolo()
```

确保你已经准备好了一个名为 `data.yaml` 的文件，该文件指定了训练和验证数据集的位置，以及类的数量和名称。

### 8. 推理代码

创建一个 `detect.py` 文件来进行推理：

```python
from ultralytics import YOLO
import cv2

def detect_yolo(image_path):
    model = YOLO('runs/train/exp/weights/best.pt')  # 替换为你的最佳权重路径
    results = model.predict(source=image_path, save=True)

if __name__ == '__main__':
    detect_yolo('path/to/test/image.jpg')
```

### 9. 评估代码

YOLOv8 提供了内置的评估函数，可以直接调用：

```python
from ultralytics import YOLO

def evaluate_yolo():
    model = YOLO('runs/train/exp/weights/best.pt')  # 替换为你的最佳权重路径
    metrics = model.val()  # 自动对验证集进行评估
    
if __name__ == '__main__':
    evaluate_yolo()
```
根据你已有的 **训练好的 YOLOv8 权重文件**，我们可以建立一个完整的 **车辆识别系统**，用于识别图像、视频或实时摄像头画面中的车辆，并展示检测结果。以下是一个 **基于 Flask 框架的 Web 识别系统** 的完整实现方案，包括：

- 前端页面上传图片/视频
- 后端调用 YOLOv8 模型进行检测
- 显示检测结果图像
- 支持摄像头实时识别（可选）

---

## ✅ 一、系统功能概述

| 功能 | 描述 |
|------|------|
| 图像检测 | 上传图片进行车辆识别 |
| 视频检测 | 上传视频进行帧级识别 |
| 实时摄像头检测 | 打开摄像头实时识别 |
| 检测结果显示 | 显示识别结果图像 |
| 模型权重加载 | 使用训练好的 `best.pt` 文件 |

---

## 🧰 二、环境依赖

确保你已经安装了以下依赖：

```bash
pip install flask opencv-python ultralytics numpy
```

---

## 📁 三、项目结构

```
vehicle_recognition_system/
├── app.py                 # Flask 主程序
├── static/
│   ├── uploads/           # 用户上传的图片/视频
│   ├── detections/        # 检测结果保存路径
│   └── css/
│       └── style.css      # 网页样式
├── templates/
│   └── index.html         # 前端页面
└── models/
    └── best.pt            # 你的训练好的YOLOv8权重文件
```

---

## 🚀 四、Flask 主程序 (`app.py`)

```python
from flask import Flask, render_template, request, jsonify
import cv2
from ultralytics import YOLO
import numpy as np
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['DETECTION_FOLDER'] = 'static/detections'

# 加载模型
model = YOLO('models/best.pt')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/load_model', methods=['POST'])
def load_model():
    global model
    return jsonify({'status': 'Model loaded'})

@app.route('/detect_image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'})

    # 保存原始图像
    original_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(original_path)

    # 检测图像
    results = model(original_path)
    for r in results:
        im = r.plot()
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        detected_path = os.path.join(app.config['DETECTION_FOLDER'], file.filename)
        cv2.imwrite(detected_path, im)

    return jsonify({
        'original': file.filename,
        'detected': file.filename
    })

@app.route('/detect_video', methods=['POST'])
def detect_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'})

    # 保存原始视频
    original_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(original_path)

    cap = cv2.VideoCapture(original_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_path = os.path.join(app.config['DETECTION_FOLDER'], file.filename)
    out = cv2.VideoWriter(output_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        for r in results:
            im = r.plot()
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            out.write(im)

    cap.release()
    out.release()

    return jsonify({
        'original': file.filename,
        'detected': file.filename
    })

@app.route('/open_camera', methods=['POST'])
def open_camera():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        for r in results:
            im = r.plot()
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            cv2.imshow('Vehicle Detection', im)
        if cv2.waitKey(1) == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    return jsonify({'status': 'Camera closed'})

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['DETECTION_FOLDER'], exist_ok=True)
    app.run(debug=True)
```

---

## 🖼️ 五、前端页面 (`templates/index.html`)

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>车辆识别系统</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
</head>
<body>
    <div class="container">
        <h1>车辆识别系统</h1>

        <div class="control-panel">
            <h2>控制面板</h2>
            <button onclick="loadModel()">加载模型</button>
            <button onclick="uploadImage()">图像检测</button>
            <button onclick="uploadVideo()">视频检测</button>
            <button onclick="openCamera()">打开摄像头</button>
            <input type="file" id="imageInput" accept="image/*" onchange="detectImage()" hidden>
            <input type="file" id="videoInput" accept="video/*" onchange="detectVideo()" hidden>
        </div>

        <div class="display-area">
            <div class="image-container">
                <h3>原始图像</h3>
                <img id="originalImage" src="" alt="Original Image">
            </div>
            <div class="image-container">
                <h3>检测图像</h3>
                <img id="detectedImage" src="" alt="Detected Image">
            </div>
        </div>
    </div>

    <script>
        function loadModel() {
            fetch('/load_model', { method: 'POST' }).then(res => res.json()).then(console.log);
        }

        function uploadImage() {
            document.getElementById('imageInput').click();
        }

        function detectImage() {
            const file = document.getElementById('imageInput').files[0];
            const formData = new FormData();
            formData.append('file', file);

            fetch('/detect_image', {
                method: 'POST',
                body: formData
            }).then(res => res.json()).then(data => {
                document.getElementById('originalImage').src = '/static/uploads/' + data.original;
                document.getElementById('detectedImage').src = '/static/detections/' + data.detected;
            });
        }

        function uploadVideo() {
            document.getElementById('videoInput').click();
        }

        function detectVideo() {
            const file = document.getElementById('videoInput').files[0];
            const formData = new FormData();
            formData.append('file', file);

            fetch('/detect_video', {
                method: 'POST',
                body: formData
            }).then(res => res.json()).then(data => {
                document.getElementById('originalImage').src = '/static/uploads/' + data.original;
                document.getElementById('detectedImage').src = '/static/detections/' + data.detected;
            });
        }

        function openCamera() {
            fetch('/open_camera', { method: 'POST' });
        }
    </script>
</body>
</html>
```

---

## 🎨 六、样式文件 (`static/css/style.css`)

```css
body {
    font-family: Arial, sans-serif;
    background-color: #f4f4f4;
    margin: 0;
    padding: 0;
}

.container {
    width: 90%;
    margin: auto;
    overflow: hidden;
    padding: 20px;
}

.control-panel {
    margin-bottom: 20px;
}

.display-area {
    display: flex;
    justify-content: space-around;
    align-items: center;
    flex-wrap: wrap;
}

.image-container {
    margin: 10px;
    text-align: center;
    border: 1px solid #ccc;
    padding: 10px;
    background: white;
    width: 40%;
}

img {
    max-width: 100%;
    height: auto;
}
```

---

、
