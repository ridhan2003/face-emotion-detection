import cv2
import numpy as np
import tensorflow as tf

# Load trained emotion model
MODEL_PATH = "emotion_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# The order MUST match the folders used during training
EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# OpenCV face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_emotions():
    # Open webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("Webcam started.")
    print("Press Q to quit.")

    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Could not read webcam frame.")
            break

        # Flip image so it behaves like a mirror
        frame = cv2.flip(frame, 1)

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(50, 50)
        )

        for (x, y, w, h) in faces:

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Crop face
            face = frame[y:y + h, x:x + w]

            # Convert BGR -> RGB
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

            # Resize to the same size used during training
            face = cv2.resize(face, (48, 48))

            # Normalize pixels
            face = face.astype("float32") / 255.0

            # Add batch dimension
            face = np.expand_dims(face, axis=0)

            # Predict emotion
            prediction = model.predict(face, verbose=0)

            emotion_index = np.argmax(prediction)
            emotion = EMOTIONS[emotion_index]
            confidence = float(prediction[0][emotion_index]) * 100

            # Display emotion
            text = f"{emotion}: {confidence:.1f}%"

            cv2.putText(
                frame,
                text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        # Display webcam
        cv2.imshow("Emotion Detection", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_emotions()