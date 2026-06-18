from ultralytics import YOLO
import cv2

# 1. Load the helmet detection model
print("Loading helmet detection model...")
try:
    model = YOLO("helmet_detection.pt")  # Replace with your actual model weight file
except Exception as e:
    print(f"FAILED TO LOAD MODEL: {e}")
    exit()

# 2. Load test image
image_path = r"C:\Users\user\Downloads\woman no helmet.jpg"  # Replace with your test image path
print(f"Loading image: {image_path}...")
img = cv2.imread(image_path)

if img is None:
    print(f"ERROR: Could not read image at {image_path}.")
else:
    # 3. Run inference
    print("Running prediction...")
    try:
        results = model.predict(img, conf=0.25, verbose=True)
        
        print("\n" + "="*30)
        print("HELMET DETECTION RESULTS")
        print("="*30)
        
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            print("No helmets or heads detected.")
        else:
            print(f"Found {len(boxes)} detections.")
            for box in boxes:
                class_id = int(box.cls[0])
                class_name = results[0].names[class_id]
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                print(f" -> [{class_name}] Confidence: {conf:.2f} | Box: {[round(x, 2) for x in xyxy]}")
        
        # 4. Generate annotated image and display it
        annotated_img = results[0].plot()
        
        # Resize for display if the image is too large (optional but recommended)
        h, w = annotated_img.shape[:2]
        if max(h, w) > 1000:
            scale = 1000 / max(h, w)
            annotated_img = cv2.resize(annotated_img, (int(w * scale), int(h * scale)))
            
        cv2.imshow("Helmet Detection Results", annotated_img)
        print("\nPress any key on the image window to close it...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
                
    except Exception as e:
        print(f"CRASH DURING PREDICTION: {e}")