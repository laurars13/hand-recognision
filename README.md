# 🖐️ Hand Recognition

A real-time hand gesture recognition project built with Python, OpenCV and MediaPipe. Detects hand gestures through a webcam and reacts to them by displaying images — built as a fun way to dive into computer vision.

---

## ✨ Gestures Detected

| Gesture | Description | Hands |
|--------|-------------|-------|
| ✌️ Peace sign | Index and middle fingers up | One hand |
| 🤘 Rock sign | Index and pinky up | Both hands |
| 👊 Both fists | All fingers curled on both hands | Both hands |
| 🫶 Heart hands | Both index and thumb tips touching | Both hands |

---

## 🚀 How It Works

Each gesture triggers a different image to appear on screen. When the gesture is no longer detected, the image closes automatically.

The project uses **MediaPipe**'s hand landmark model, which tracks **21 key points** on each hand in real time. Gestures are detected by analyzing the position and relationship between these landmarks — no machine learning training required.

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square&logo=google&logoColor=white)

---

## ⚙️ Installation

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/hand-recognition.git
cd hand-recognition
```

**2. Install dependencies**
```bash
pip install opencv-python mediapipe
```

**3. Run**
```bash
python main.py
```

Press **Q** to quit.

---

## 📁 Project Structure

```
hand-recognition/
├── main.py        # Main script — camera loop, gesture detection, image display
└── assets/        # Images triggered by gestures
```

---

## 📚 What I Learned

- How to use **MediaPipe** hand landmark detection
- Working with **OpenCV** for real-time video processing
- How to detect gestures by analyzing **x/y coordinates** of hand landmarks
- Managing multiple **OpenCV windows** dynamically
- Handling **two-hand interactions** by comparing landmarks across hands

---

*Made with 🖐️ by [Laura Rami](https://github.com/laurars13)*