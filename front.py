import os
import cv2
import math
import uuid
from flask import Flask, render_template, request, redirect, url_for

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Model paths
BASE_DIR = app.root_path
faceProto = os.path.join(BASE_DIR, "opencv_face_detector.pbtxt")
faceModel = os.path.join(BASE_DIR, "opencv_face_detector_uint8.pb")
ageProto = os.path.join(BASE_DIR, "age_deploy.prototxt")
ageModel = os.path.join(BASE_DIR, "age_net.caffemodel")
genderProto = os.path.join(BASE_DIR, "gender_deploy.prototxt")
genderModel = os.path.join(BASE_DIR, "gender_net.caffemodel")

# Load models
faceNet = cv2.dnn.readNet(faceModel, faceProto)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
genderList = ['Male', 'Female']

def highlightFace(net, frame, conf_threshold=0.7):
    frameOpencvDnn = frame.copy()
    frameHeight = frameOpencvDnn.shape[0]
    frameWidth = frameOpencvDnn.shape[1]
    blob = cv2.dnn.blobFromImage(frameOpencvDnn, 1.0, (300, 300), [104, 117, 123], True, False)
    net.setInput(blob)
    detections = net.forward()
    faceBoxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            faceBoxes.append([x1, y1, x2, y2])
    return faceBoxes

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return redirect(request.url)
    
    file = request.files['image']
    if file.filename == '':
        return redirect(request.url)
    
    if file:
        file_ext = os.path.splitext(file.filename)[1]
        unique_id = str(uuid.uuid4())
        orig_filename = f"original_{unique_id}{file_ext}"
        annotated_filename = f"annotated_{unique_id}{file_ext}"
        
        orig_path = os.path.join(app.config['UPLOAD_FOLDER'], orig_filename)
        annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], annotated_filename)
        
        file.save(orig_path)
        
        frame = cv2.imread(orig_path)
        if frame is None:
            return render_template('index.html', error="Failed to process image. Make sure it is a valid format.")
        
        faceBoxes = highlightFace(faceNet, frame)
        if not faceBoxes:
            return render_template('index.html', 
                                   error="No faces detected in the image. Try another image with clearer face lighting.",
                                   orig_img=orig_filename)
            
        annotated_frame = frame.copy()
        padding = 20
        results = []
        
        for idx, faceBox in enumerate(faceBoxes):
            # Crop face
            face = frame[max(0, faceBox[1] - padding):min(faceBox[3] + padding, frame.shape[0] - 1),
                         max(0, faceBox[0] - padding):min(faceBox[2] + padding, frame.shape[1] - 1)]
            
            if face.size == 0:
                continue
                
            blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
            
            # Predict Gender
            genderNet.setInput(blob)
            genderPreds = genderNet.forward()
            gender = genderList[genderPreds[0].argmax()]
            gender_conf = genderPreds[0].max()
            
            # Predict Age
            ageNet.setInput(blob)
            agePreds = ageNet.forward()
            age = ageList[agePreds[0].argmax()][1:-1] # Remove parentheses
            age_conf = agePreds[0].max()
            
            results.append({
                'index': idx + 1,
                'gender': gender,
                'gender_confidence': f"{gender_conf * 100:.1f}%",
                'age': age,
                'age_confidence': f"{age_conf * 100:.1f}%"
            })
            
            # Draw on annotated image
            cv2.rectangle(annotated_frame, (faceBox[0], faceBox[1]), (faceBox[2], faceBox[3]), (46, 204, 113), max(2, int(frame.shape[0]/150)), 8)
            label = f"#{idx+1}: {gender}, {age}yrs"
            cv2.putText(annotated_frame, label, (faceBox[0], faceBox[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (52, 152, 219), 2, cv2.LINE_AA)
            
        cv2.imwrite(annotated_path, annotated_frame)
        
        return render_template('index.html', 
                               orig_img=orig_filename, 
                               annotated_img=annotated_filename, 
                               results=results)

if __name__ == '__main__':
    app.run(debug=True, port=5001)
