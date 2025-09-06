import cv2
from ultralytics import YOLO
import requests 

# --- NETWORK SETUP ---
# IMPORTANT: Replace this with the IP address of your ESP32
ESP32_IP_ADDRESS = "254" 
# The full URL for our blink command
blink_url = f"http://{ESP32_IP_ADDRESS}/blink"
# ---------------------

# Load the YOLOv8n model
model = YOLO('yolov8n.pt')
class_names = model.names

# Initialize video capture
video_capture = cv2.VideoCapture(0)
print("Starting webcam with YOLOv8... Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    results = model(frame)
    person_detected = False

    for result in results:
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls[0])
            if class_names[class_id] == 'person':
                person_detected = True
                break
        if person_detected:
            break

    # If a person was detected, send a web request to the ESP32
    if person_detected:
        print("Person Detected!  *Sending command wirelessly to blink LED*")
        try:
            # Send the GET request to the ESP32's /blink URL
            response = requests.get(blink_url, timeout=1)
            print(f"ESP32 says: {response.text}")
        except requests.exceptions.RequestException as e:
            # This will catch errors if the ESP32 is not connected
            print(f"Could not connect to ESP32: {e}")

    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv8 Live Detection - Press q to quit", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
video_capture.release()
cv2.destroyAllWindows()
print("Webcam turned off.")
