import cv2
import mediapipe as mp
from pathlib import Path

# 1. Load the image
image_path = "data/sample/face.jpg"
image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    exit()

# 2. Get image dimensions
height, width, _ = image.shape

# 3. Initialize MediaPipe face detector
mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=1,  #short range --> 0 , full range --> 1
    min_detection_confidence=0.5 #min confidence for a detection to be accepted
)

# 4. Convert BGR image to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 5. Detect faces
results = face_detector.process(rgb_image)

# 6. Create output directory
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

if results.detections:

    for i, detection in enumerate(results.detections):

        # Get bounding box
        bbox = detection.location_data.relative_bounding_box

        x = int(bbox.xmin * width)
        y = int(bbox.ymin * height)
        w = int(bbox.width * width)
        h = int(bbox.height * height)

        # Keep coordinates inside image boundaries
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Crop face
        face = image[y1:y2, x1:x2]

        # Save cropped face
        cv2.imwrite(
            str(output_dir / f"face_{i + 1}.jpg"),
            face
        )

        print(f"Face {i + 1} detected and saved!")

    # Save image with bounding boxes
    cv2.imwrite(
        str(output_dir / "detected_faces.jpg"),
        image
    )

else:
    print("No faces detected!")

# 7. Release detector
face_detector.close()