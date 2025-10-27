import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops
from math import sqrt

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# === GLCM Özelliklerini Çıkar (yüz bölgesine odaklanır) ===
def extract_glcm_features(image_path):
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"⚠️ Resim okunamadı: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Yüz tespiti
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        roi = gray  
    else:
        x, y, w, h = faces[0]  
        roi = gray[y:y+h, x:x+w]

    max_level = int(roi.max()) + 1  
    
    # GLCM hesapla
    matrix = graycomatrix(
        roi,
        distances=[1],
        angles=[0],
        levels=max_level,
        symmetric=True,
        normed=True
    )
    features = {
        "contrast": graycoprops(matrix, 'contrast')[0, 0],
        "correlation": graycoprops(matrix, 'correlation')[0, 0],
        "energy": graycoprops(matrix, 'energy')[0, 0],
        "homogeneity": graycoprops(matrix, 'homogeneity')[0, 0],
        "dissimilarity": graycoprops(matrix, 'dissimilarity')[0, 0],
        "ASM": graycoprops(matrix, 'ASM')[0, 0],
    }
    
    return features, faces, image

# === Veri Kümesini Oku ===
def load_dataset(base_dir="train"):
    data = []
    for person_dir in os.listdir(base_dir):
        person_path = os.path.join(base_dir, person_dir)
        if not os.path.isdir(person_path):
            continue
        for emotion_dir in os.listdir(person_path):
            emotion_path = os.path.join(person_path, emotion_dir)
            if not os.path.isdir(emotion_path):
                continue
            for file in os.listdir(emotion_path):
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    img_path = os.path.join(emotion_path, file)
                    try:
                        features, _, _ = extract_glcm_features(img_path)
                        features["person"] = person_dir
                        features["emotion"] = emotion_dir
                        data.append(features)
                    except ValueError as e:
                        print(e)
    return pd.DataFrame(data)

# === Test Görselini Analiz Et ===
def analyze_test_image(test_image_path, dataset_df):

    test_features, faces, test_img = extract_glcm_features(test_image_path)

    def euclidean_distance(row):
        return sqrt(sum((row[f] - test_features[f]) ** 2 for f in ['contrast', 'correlation', 'energy', 'homogeneity', 'dissimilarity', 'ASM']))

    dataset_df["distance"] = dataset_df.apply(euclidean_distance, axis=1)
    nearest = dataset_df.loc[dataset_df["distance"].idxmin()]

    print(f"🔹 En yakın kişi: {nearest['person']}")
    print(f"🔹 Duygu: {nearest['emotion']}")
    print(f"🔹 Öklid Mesafesi: {nearest['distance']:.4f}")

    # Yüzü kutu içine al ve göster
    for (x, y, w, h) in faces:
        cv2.rectangle(test_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.imshow("Test Yüzü", test_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# === Ana Program ===
if __name__ == "__main__":
    # Dataset’i yükle
    dataset = load_dataset("train")  # train klasörü
    print(f"✅ Veri kümesi yüklendi: {len(dataset)} kayıt")

    # Test görseli yolu 
    test_image = r"C:\Users\ARIFENESKARAHAN\Desktop\GLMC_Project\test\test.jpg"

    # Test görselini analiz et ve yüzü göster
    analyze_test_image(test_image, dataset)
