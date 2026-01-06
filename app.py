import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from flask import Flask,request,render_template
import cv2
import base64

app = Flask(__name__)

model = tf.keras.models.load_model(r"C:\pikminpostcard.keras")

model.summary() #摘要

print("✅ 模型載入成功")

# 載入圖片
# img = image.load_img(
#     "test.png ",
#     target_size=(224, 224)  # ⚠ 一定要和訓練時一樣
# )
# img_array = image.img_to_array(img)
# img_array = img_array / 255.0  # 如果你訓練時有做正規化
# img_array = np.expand_dims(img_array, axis=0)

# 預測
# pred = model.predict(img_array)
# print("預測結果：", pred)
# print("預測類別：", pred.argmax())

def fix_img(img,size=224):
    height,width = img.shape[:2]
    scale = size / max(height,width)

    new_w = int(width * scale)
    new_h = int(height * scale)

    resized = cv2.resize(img,(new_w,new_h))


    #計算要補多少邊長

    top = (size - new_h) // 2 # 希望上、下 各50% ，通常照片的目標特徵都是在照片中間
    bottom = size - new_h - top
    left = (size - new_w) // 2
    right = size - new_w - left

    #填滿邊界

    new_img = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT,value=(0,0,0)) #填滿黑色
    return new_img


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    labels = ['花', '蘑菇', '探測器']
    file = request.files["image"]
    
    #從Flask上傳要辨識的檔案
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    img = fix_img(img)
    
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    result = labels[pred.argmax()]
    confidence = float(pred.max())
    
    # 圖片轉 base64 給 HTML 顯示
    encoded_img = base64.b64encode(file_bytes).decode("utf-8")
    
    return render_template("result.html",
                           result=result,
                           confidence=round(confidence,3),
                           image=encoded_img)

@app.route("/test")
def test_page():
    return """
    <h2>Image Test</h2>
    <form action="/predict" method="post" enctype="multipart/form-data">
        <input type="file" name="image">
        <button type="submit">Predict</button>
    </form>
    """
    

if __name__ == "__main__":
    app.run(debug=True)