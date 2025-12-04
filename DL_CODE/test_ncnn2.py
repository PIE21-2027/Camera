import cv2
import numpy as np
import ncnn
import os
from typing import List, Tuple

class YoloV5NCNN:
    def __init__(self, param_path: str, bin_path: str, input_size: Tuple[int, int] = (640, 640)):
        """
        Initialize YOLOv5 NCNN model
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
        
        # AJOUT: Liste des IDs correspondant aux véhicules (COCO dataset)
        # 2=car, 3=motorcycle, 5=bus, 7=truck
        self.vehicle_class_ids = [2, 3, 5, 7] 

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
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        return self.detect_image(img)
    
    def detect_image(self, img: np.ndarray) -> List[dict]:
        """
        Run object detection on an image array
        """
        img_height, img_width = img.shape[:2]
        
        # Preprocess image
        img_resized = cv2.resize(img, (self.input_width, self.input_height))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        mat_in = ncnn.Mat.from_pixels(img_rgb, ncnn.Mat.PixelType.PIXEL_RGB, 
                                      self.input_width, self.input_height)
        mat_in.substract_mean_normalize(self.mean_vals, self.norm_vals)
        
        ex = self.net.create_extractor()
        ex.input("in0", mat_in)
        
        out = ncnn.Mat()
        ret = ex.extract("out0", out)
        
        if ret != 0:
            print(f"Failed to extract output, return code: {ret}")
            return []
        
        # --- LOGIQUE DE DÉTECTION ROBUSTE ---
        
        boxes = []
        confidences = []
        class_ids = []
        
        # Cas 1 : Sortie Transposée (Format PNNX / YOLOv5u)
        if out.h <= 100: 
            # print(f"Debug: Mode Transposé détecté ({out.h} lignes)")
            
            row_cx = np.array(out.row(0))
            row_cy = np.array(out.row(1))
            row_w  = np.array(out.row(2))
            row_h  = np.array(out.row(3))
            
            if out.h == 84: 
                # YOLOv5u (Anchor-free): Pas de score "objectness". 
                # Les scores de classe servent de confiance.
                # Rows 4-83 = Classes
                
                # On récupère toutes les scores de classes
                # Note: Pour optimiser, on pourrait ne pas tout convertir, mais en Python c'est le plus simple
                all_scores = np.zeros((80, out.w))
                for i in range(80):
                    all_scores[i] = np.array(out.row(i + 4))
                
                # Pour chaque ancre, on trouve la classe max et son score
                max_scores = np.max(all_scores, axis=0)
                max_class_ids = np.argmax(all_scores, axis=0)
                
                # Filtrage
                candidates = np.where(max_scores >= self.conf_threshold)[0]
                
                for i in candidates:
                    conf = float(max_scores[i])
                    cls_id = int(max_class_ids[i])
                    
                    # --- FILTRE VEHICULES SEULEMENT ---
                    if cls_id not in self.vehicle_class_ids:
                        continue
                    # ----------------------------------

                    cx, cy = row_cx[i], row_cy[i]
                    w, h = row_w[i], row_h[i]
                    
                    # Normalisation
                    x = (cx - w/2) / self.input_width * img_width
                    y = (cy - h/2) / self.input_height * img_height
                    w = w / self.input_width * img_width
                    h = h / self.input_height * img_height
                    
                    boxes.append([int(x), int(y), int(w), int(h)])
                    confidences.append(conf)
                    class_ids.append(cls_id)

            elif out.h == 85:
                # YOLOv5 Standard: Row 4 = Objectness, Rows 5-84 = Classes
                obj_scores = np.array(out.row(4))
                
                # Pré-filtre sur l'objectness pour aller vite
                candidates = np.where(obj_scores >= self.conf_threshold)[0]
                
                if len(candidates) > 0:
                    # On ne charge les classes que pour les candidats
                    class_matrix = np.zeros((len(candidates), 80))
                    for c in range(80):
                        class_matrix[:, c] = np.array(out.row(c + 5))[candidates]
                    
                    max_cls_scores = np.max(class_matrix, axis=1)
                    max_cls_ids = np.argmax(class_matrix, axis=1)
                    
                    for k, idx in enumerate(candidates):
                        final_conf = float(obj_scores[idx] * max_cls_scores[k])
                        cls_id = int(max_cls_ids[k])

                        # --- FILTRE VEHICULES SEULEMENT ---
                        if cls_id not in self.vehicle_class_ids:
                            continue
                        # ----------------------------------
                        
                        if final_conf >= self.conf_threshold:
                            cx, cy = row_cx[idx], row_cy[idx]
                            w, h = row_w[idx], row_h[idx]
                            
                            x = (cx - w/2) / self.input_width * img_width
                            y = (cy - h/2) / self.input_height * img_height
                            w = w / self.input_width * img_width
                            h = h / self.input_height * img_height
                            
                            boxes.append([int(x), int(y), int(w), int(h)])
                            confidences.append(final_conf)
                            class_ids.append(int(max_cls_ids[k]))

        else:
            # Cas 2 : Sortie Standard [N, 85] (Ancres en lignes)
            for i in range(out.h):
                row = np.array(out.row(i))
                box_score = row[4]
                if box_score >= self.conf_threshold:
                    classes_scores = row[5:]

                    # --- FILTRE VEHICULES SEULEMENT ---
                    if int(class_id) not in self.vehicle_class_ids:
                        continue
                    # ----------------------------------

                    class_id = np.argmax(classes_scores)
                    class_score = classes_scores[class_id]
                    conf = float(box_score * class_score)
                    
                    if conf >= self.conf_threshold:
                        cx, cy, w, h = row[0], row[1], row[2], row[3]
                        x = (cx - w/2) / self.input_width * img_width
                        y = (cy - h/2) / self.input_height * img_height
                        w = w / self.input_width * img_width
                        h = h / self.input_height * img_height
                        
                        boxes.append([int(x), int(y), int(w), int(h)])
                        confidences.append(conf)
                        class_ids.append(int(class_id))

        # --- NON-MAXIMUM SUPPRESSION (NMS) ---
        # Essentiel pour éviter d'avoir 50 cadres sur la même voiture
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)
        
        final_detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                # Sécurité pour éviter les index hors limites
                cid = class_ids[i]
                
                # MODIFICATION: Force le label "car" pour tous les véhicules détectés
                if cid in self.vehicle_class_ids:
                    label_name = "car"
                else:
                    label_name = self.class_names[cid] if cid < len(self.class_names) else f"Class {cid}"
                
                final_detections.append({
                    'box': boxes[i],
                    'confidence': confidences[i],
                    'class_id': cid,
                    'label': label_name # AJOUT CRUCIAL
                })
        
        return final_detections
    
    def draw_detections(self, img: np.ndarray, detections: List[dict]) -> np.ndarray:
        result_img = img.copy()
        for detection in detections:
            x, y, w, h = detection['box']
            label = detection['label']
            confidence = detection['confidence']
            class_id = detection['class_id']
            
            color = (int(hash(str(class_id)) % 255), 
                     int(hash(str(class_id*2)) % 255), 
                     int(hash(str(class_id*3)) % 255))
            
            cv2.rectangle(result_img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(result_img, f"{label}: {confidence:.2f}", (x, y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return result_img
    
    def set_conf_threshold(self, threshold: float) -> None:
        self.conf_threshold = threshold
    
    def set_nms_threshold(self, threshold: float) -> None:
        self.nms_threshold = threshold

if __name__ == "__main__":
    # Récupère le dossier où se trouve ce script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Chemins absolus
    param_path = os.path.join(base_dir, "nn/yolov5nu_ncnn_model/model.ncnn.param")
    bin_path = os.path.join(base_dir, "nn/yolov5nu_ncnn_model/model.ncnn.bin")
    image_path = os.path.join(base_dir, "photos/13.jpg")

    detector = YoloV5NCNN(param_path, bin_path)
    
    img = cv2.imread(image_path)
    if img is None:
        print("Erreur image")
        exit()
        
    img = cv2.flip(img, 0)
    img = cv2.resize(img, (640, 360))
    
    detections = detector.detect_image(img)
    print(f"Détections trouvées : {len(detections)}")
    print(detections)
    
    result_img = detector.draw_detections(img, detections)
    
    cv2.imwrite("result.jpg", result_img)
    cv2.imshow("YOLOv5 NCNN", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()