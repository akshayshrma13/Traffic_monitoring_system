"""Facial Recognition Module - OPTIONAL, explicitly called only"""

import os
import numpy as np
from deepface import DeepFace
from .config import Config


class FaceRecognitionProcessor:
    """
    Handles facial recognition using DeepFace (Facenet512).
    NOTE: This is OPTIONAL and only called explicitly, not in main pipeline.
    """
    
    def __init__(self):
        """Initialize face recognition processor"""
        self.face_db = None
        self.similarity_threshold = 0.60  # Cosine similarity threshold for Facenet512
    
    def load_face_database(self):
        """
        Load face embeddings from the face_database folder.
        Database should contain pre-computed embeddings (from facial_recognition.ipynb).
        
        Returns:
            Dictionary mapping names to embedding vectors
        """
        try:
            db_path = Config.FACE_DATABASE_FOLDER
            
            if not os.path.exists(db_path):
                raise FileNotFoundError(f"Face database folder not found: {db_path}")
            
            # Load embeddings from database
            # Expected format: {name: embedding_vector}
            # This assumes embeddings are saved in a format you've prepared
            import json
            
            embeddings_file = os.path.join(db_path, "embeddings.json")
            if os.path.exists(embeddings_file):
                with open(embeddings_file, "r") as f:
                    self.face_db = json.load(f)
            else:
                # If no embeddings file, try to load from numpy files in directory
                self.face_db = {}
                for filename in os.listdir(db_path):
                    if filename.endswith(".npy"):
                        name = filename.replace(".npy", "")
                        embedding = np.load(os.path.join(db_path, filename))
                        self.face_db[name] = embedding.tolist()
            
            return self.face_db
        
        except Exception as e:
            print(f"Error loading face database: {e}")
            return {}
    
    def detect_faces(self, image):
        """
        Detect faces in an image and match them against the face database.
        
        Args:
            image: Input image (BGR)
        
        Returns:
            List of detected faces with identities
            [
                {
                    "box": [x1, y1, x2, y2],
                    "identity": "John Doe",
                    "confidence": 0.92,
                    "distance": 0.35
                },
                ...
            ]
        """
        try:
            if self.face_db is None:
                self.load_face_database()
            
            if not self.face_db:
                return []
            
            # Detect faces using RetinaFace backend
            try:
                face_objs = DeepFace.extract_faces(
                    img_path=image,
                    detector_backend="retinaface",
                    enforce_detection=False,
                    align=True
                )
            except Exception as e:
                return []
            
            results = []
            
            for face_obj in face_objs:
                try:
                    # Get face coordinates
                    facial_area = face_obj.get("facial_area", {})
                    x = facial_area.get("x", 0)
                    y = facial_area.get("y", 0)
                    w = facial_area.get("w", 0)
                    h = facial_area.get("h", 0)
                    
                    box = [x, y, x + w, y + h]
                    
                    # Extract face image
                    face_img = face_obj.get("face")
                    
                    if face_img is None:
                        continue
                    
                    # Get embedding for this face using Facenet512
                    embedding = DeepFace.represent(
                        img_path=face_img,
                        model_name="Facenet512",
                        enforce_detection=False
                    )
                    
                    if not embedding or len(embedding) == 0:
                        continue
                    
                    face_embedding = np.array(embedding[0]["embedding"])
                    
                    # Find best match in database using cosine similarity
                    best_match = self._find_best_match(face_embedding)
                    
                    if best_match:
                        name, confidence, distance = best_match
                        results.append({
                            "box": box,
                            "identity": name,
                            "confidence": confidence,
                            "distance": distance
                        })
                
                except Exception as e:
                    continue
            
            return results
        
        except Exception as e:
            print(f"Error detecting faces: {e}")
            return []
    
    def _find_best_match(self, face_embedding):
        """
        Find best matching face in database using cosine similarity.
        
        Args:
            face_embedding: Embedding vector for detected face
        
        Returns:
            Tuple of (name, confidence, distance) or None if no match above threshold
        """
        if not self.face_db:
            return None
        
        best_distance = float('inf')
        best_name = None
        
        face_embedding = np.array(face_embedding)
        
        for name, db_embedding in self.face_db.items():
            db_embedding = np.array(db_embedding)
            
            # Compute cosine distance (1 - cosine_similarity)
            distance = self._cosine_distance(face_embedding, db_embedding)
            
            if distance < best_distance:
                best_distance = distance
                best_name = name
        
        # Convert distance to confidence (lower distance = higher confidence)
        if best_distance < 1.0:  # Valid distance range
            confidence = 1.0 - best_distance
        else:
            confidence = 0.0
        
        # Check if distance is below threshold (i.e., good match)
        if best_distance <= (1.0 - self.similarity_threshold):
            return (best_name, confidence, best_distance)
        
        return None
    
    @staticmethod
    def _cosine_distance(vec1, vec2):
        """
        Calculate cosine distance between two vectors.
        Distance = 1 - cosine_similarity
        
        Args:
            vec1, vec2: Embedding vectors
        
        Returns:
            Cosine distance (0 to 2, where 0 is identical, 2 is opposite)
        """
        vec1 = np.array(vec1).flatten()
        vec2 = np.array(vec2).flatten()
        
        # Normalize vectors
        vec1_norm = vec1 / (np.linalg.norm(vec1) + 1e-8)
        vec2_norm = vec2 / (np.linalg.norm(vec2) + 1e-8)
        
        # Cosine similarity
        cosine_sim = np.dot(vec1_norm, vec2_norm)
        
        # Cosine distance
        return 1.0 - cosine_sim
