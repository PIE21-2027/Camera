import cv2
import numpy as np
import ncnn
from typing import List, Tuple

class YoloV5NCNN:
    def __init__(self, param_path: str, bin_path: str, input_size: Tuple[int, int] = (640, 640)):
        """
        Initialize YOLOv5 NCNN model
        
        Args:
            param_path: Path to the NCNN .param file
            bin_path: Path to the NCNN .bin file
            input_size: Input size as (width, height), default is 640x640
        """
        self.net = ncnn.Net()
        self.net.load_param(param_path)
        self.net.load_model(bin_path)
        
        self.input_width, self.input_height = input_size
        self.mean_vals = [0, 0, 0]
        self.norm_vals = [1/255.0, 1/255.0, 1/255.0]
        
        # Default parameters for YOLOv5
        self.conf_threshold = 0.25
        self.nms_threshold = 0.45
        self.class_names = self._get_class_names()

    def _get_class_names(self) -> List[str]:
        """Get COCO class names"""
        return [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
            "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
            "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
            "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
            "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
            "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
        ]

    def detect(self, img_path: str) -> List[dict]:
        """
        Run object detection on an image
        
        Args:
            img_path: Path to the input image
            
        Returns:
            List of detection results, each containing:
            - 'class_id': class ID
            - 'label': class name
            - 'confidence': detection confidence
            - 'box': bounding box as [x, y, width, height]
        """
        # Read the image
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        return self.detect_image(img)
    
    def detect_image(self, img: np.ndarray) -> List[dict]:
        """
        Run object detection on an image array
        
        Args:
            img: OpenCV image array (BGR format)
            
        Returns:
            List of detection results
        """
        img_height, img_width = img.shape[:2]
        
        # Preprocess image
        # NCNN requires specific preprocessing steps
        img_resized = cv2.resize(img, (self.input_width, self.input_height))
        # Convert to RGB (from BGR)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # Create NCNN Mat directly
        mat_in = ncnn.Mat.from_pixels(img_rgb, ncnn.Mat.PixelType.PIXEL_RGB, 
                                      self.input_width, self.input_height)
        
        # Apply normalization
        mat_in.substract_mean_normalize(self.mean_vals, self.norm_vals)
        
        # Create NCNN extractor
        ex = self.net.create_extractor()
        
        # Set input
        ex.input("in0", mat_in)
        
        # Extract output
        out = ncnn.Mat()
        ret = ex.extract("out0", out)
        
        if ret != 0:
            print(f"Failed to extract output, return code: {ret}")
            return []
        
        # Post-process detections
        filtered_detections = []
        
        # Detect output shape type
        # Type A: [85, N] (Transposed - Features as rows) -> Common in PNNX export
        # Type B: [N, 85] (Standard - Anchors as rows)
        
        # Heuristic: If height is small (e.g. 85), it's transposed. 
        # If height is large (e.g. 6300), it's standard.
        
        if out.h <= 100: 
            # --- TRANSPOSED CASE [85, N] ---
            # print(f"Debug: Detected Transposed Output {out.h}x{out.w}")
            
            # 1. Get Objectness Scores (Row 4) efficiently
            obj_scores = np.array(out.row(4))
            
            # 2. Filter candidates by threshold immediately (Vectorized operation)
            candidate_indices = np.where(obj_scores >= self.conf_threshold)[0]
            
            if len(candidate_indices) > 0:
                # Pre-load coordinate rows
                row_x = np.array(out.row(0))
                row_y = np.array(out.row(1))
                row_w = np.array(out.row(2))
                row_h = np.array(out.row(3))
                
                # Extract class scores for candidates only
                # We build a matrix of shape [Num_Candidates, 80]
                # This is faster than looping 80 times per candidate
                num_classes = out.h - 5
                class_matrix = np.zeros((len(candidate_indices), num_classes))
                
                for c in range(num_classes):
                    # Row index in NCNN mat is c + 5
                    row_data = np.array(out.row(c + 5))
                    class_matrix[:, c] = row_data[candidate_indices]
                
                # Find max class for each candidate
                max_class_ids = np.argmax(class_matrix, axis=1)
                max_class_scores = np.max(class_matrix, axis=1)
                
                for k, idx in enumerate(candidate_indices):
                    box_score = obj_scores[idx]
                    class_score = max_class_scores[k]
                    class_id = max_class_ids[k]
                    
                    confidence = float(box_score * class_score)
                    
                    if confidence >= self.conf_threshold:
                        cx, cy = row_x[idx], row_y[idx]
                        w, h = row_w[idx], row_h[idx]
                        
                        # Normalize coordinates
                        x = (cx - w/2) / self.input_width * img_width
                        y = (cy - h/2) / self.input_height * img_height
                        w = w / self.input_width * img_width
                        h = h / self.input_height * img_height
                        
                        filtered_detections.append({
                            'box': [x, y, w, h],
                            'confidence': confidence,
                            'class_id': int(class_id)
                        })

        else:
            # --- STANDARD CASE [N, 85] ---
            # print(f"Debug: Detected Standard Output {out.h}x{out.w}")
            rows = out.h
            for i in range(rows):
                row_values = np.array(out.row(i))
                
                box_score = row_values[4]
                if box_score < self.conf_threshold:
                    continue
                    
                classes_scores = row_values[5:]
                class_id = np.argmax(classes_scores)
                class_score = classes_scores[class_id]
                
                confidence = float(box_score * class_score)
                
                if confidence >= self.conf_threshold:
                    cx, cy = row_values[0], row_values[1]
                    w, h = row_values[2], row_values[3]
                    
                    x = (cx - w/2) / self.input_width * img_width
                    y = (cy - h/2) / self.input_height * img_height
                    w = w / self.input_width * img_width
                    h = h / self.input_height * img_height
                    
                    filtered_detections.append({
                        'box': [x, y, w, h],
                        'confidence': confidence,
                        'class_id': int(class_id)
                    })
        
        return filtered_detections
    
    def draw_detections(self, img: np.ndarray, detections: List[dict]) -> np.ndarray:
        """
        Draw detection results on the image
        
        Args:
            img: Original image
            detections: List of detection results
            
        Returns:
            Image with drawn detections
        """
        result_img = img.copy()
        
        for detection in detections:
            # Get box coordinates
            x, y, w, h = detection['box']
            x, y, w, h = int(x), int(y), int(w), int(h)
            
            # Get class information
            class_id = detection['class_id']
            label = detection['label']
            confidence = detection['confidence']
            
            # Generate random color based on class id
            color = (int(hash(str(class_id)) % 255), 
                     int(hash(str(class_id*2)) % 255), 
                     int(hash(str(class_id*3)) % 255))
            
            # Draw box
            cv2.rectangle(result_img, (x, y), (x + w, y + h), color, 2)
            
            # Draw label
            label_text = f"{label}: {confidence:.2f}"
            cv2.putText(result_img, label_text, (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
        return result_img
    
    def set_conf_threshold(self, threshold: float) -> None:
        """Set confidence threshold"""
        self.conf_threshold = threshold
    
    def set_nms_threshold(self, threshold: float) -> None:
        """Set NMS threshold"""
        self.nms_threshold = threshold

# Example usage
if __name__ == "__main__":
    # Initialize YOLOv5 NCNN detector
    detector = YoloV5NCNN(
        param_path="nn/yolov5nu_ncnn_model/model.ncnn.param",
        bin_path="nn/yolov5nu_ncnn_model/model.ncnn.bin"
    )
    
    # Run detection on image
    image_path = "photos/13.jpg"

    
    # Method 2: Using image array
    img = cv2.imread(image_path)
    img = cv2.flip(img, 0)
    img = cv2.resize(img, (640, 360))
    detections = detector.detect_image(img)
    
    # Draw detections
    result_img = detector.draw_detections(img, detections)

    print(detections)
    
    # Display results
    for detection in detections:
        print(f"Detected {detection['label']} with confidence {detection['confidence']:.2f}")
    
    # Save result
    cv2.imwrite("result.jpg", result_img)
    
    # Display (if running in environment with display)
    cv2.imshow("YOLOv5 NCNN Detection", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()