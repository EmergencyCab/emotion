import cv2
import numpy as np
import math
from deepface import DeepFace
from ultralytics import YOLO
from datetime import datetime, timedelta
from collections import defaultdict, deque
import json
import csv
from pathlib import Path


class EmotionTracker:
    """Enhanced emotion detection with temporal tracking and data export"""
    
    def __init__(self, smoothing_window=5, confidence_threshold=0.6):
        # Models
        self.yolo_model = YOLO("yolov8n.pt")
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Emotion colors - bright and visible (BGR format)
        self.emotion_colors = {
            'angry': (0, 0, 255),        # Bright Red
            'disgust': (0, 255, 0),      # Bright Green
            'fear': (255, 0, 255),       # Bright Magenta
            'happy': (0, 215, 255),      # Bright Orange
            'sad': (255, 100, 0),        # Bright Blue
            'surprise': (255, 255, 0),   # Bright Cyan
            'neutral': (255, 255, 255)   # White
        }
        
        # Tracking parameters
        self.smoothing_window = smoothing_window
        self.confidence_threshold = confidence_threshold
        
        # Data storage
        self.emotion_history = []  # List of (timestamp, emotion, confidence)
        self.emotion_durations = defaultdict(float)  # Total time per emotion
        self.emotion_segments = []  # List of (start_time, end_time, emotion)
        self.current_emotion = None
        self.current_emotion_start = None
        
        # Temporal smoothing
        self.emotion_buffer = deque(maxlen=smoothing_window)
        
        # Face tracking
        self.tracked_faces = {}
        self.next_face_id = 0
        self.occupied_regions = []  # Track label positions to avoid overlap
        
        # Session info
        self.session_start = datetime.now()
        self.output_dir = Path("emotion_data")
        self.output_dir.mkdir(exist_ok=True)
        
    def _get_iou(self, box1, box2):
        """Calculate Intersection over Union for face tracking"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def _match_face(self, face_box, iou_threshold=0.3):
        """Match detected face to tracked face or create new ID"""
        best_match = None
        best_iou = iou_threshold
        
        for face_id, tracked_data in self.tracked_faces.items():
            tracked_box = tracked_data['box']
            iou = self._get_iou(face_box, tracked_box)
            if iou > best_iou:
                best_iou = iou
                best_match = face_id
        
        if best_match is not None:
            self.tracked_faces[best_match]['box'] = face_box
            self.tracked_faces[best_match]['last_seen'] = datetime.now()
            return best_match
        else:
            # Create new face ID
            new_id = self.next_face_id
            self.next_face_id += 1
            self.tracked_faces[new_id] = {
                'box': face_box,
                'last_seen': datetime.now(),
                'emotion_buffer': deque(maxlen=self.smoothing_window)
            }
            return new_id
    
    def _cleanup_lost_faces(self, timeout_seconds=2):
        """Remove faces that haven't been seen recently"""
        current_time = datetime.now()
        lost_faces = []
        
        for face_id, data in self.tracked_faces.items():
            if (current_time - data['last_seen']).total_seconds() > timeout_seconds:
                lost_faces.append(face_id)
        
        for face_id in lost_faces:
            del self.tracked_faces[face_id]
    
    def _find_non_overlapping_position(self, x1, y1, x2, y2, label_width, label_height):
        """Find a position for the label that doesn't overlap with existing labels"""
        # Try positions in order: above, below, left, right
        positions = [
            (x1, y1 - label_height - 15),  # Above
            (x1, y2 + 15),                  # Below
            (x1 - label_width - 15, y1),    # Left
            (x2 + 15, y1)                   # Right
        ]
        
        for pos_x, pos_y in positions:
            # Check if this position overlaps with any existing labels
            overlaps = False
            for (ox, oy, ow, oh) in self.occupied_regions:
                if not (pos_x + label_width < ox or pos_x > ox + ow or
                        pos_y + label_height < oy or pos_y > oy + oh):
                    overlaps = True
                    break
            
            if not overlaps and pos_x > 0 and pos_y > 0:
                return pos_x, pos_y
        
        # If all positions overlap, just use above position
        return x1, y1 - label_height - 15
    
    def detect_emotion(self, face_img):
        """Detect emotion with confidence score"""
        try:
            res = DeepFace.analyze(
                face_img, 
                actions=['emotion'], 
                enforce_detection=False,
                silent=True
            )
            
            if isinstance(res, list):
                res = res[0]
            
            emotion = res['dominant_emotion']
            confidence = res['emotion'][emotion] / 100.0
            
            return emotion, confidence
        except Exception as e:
            return None, 0.0
    
    def _smooth_emotion(self, face_id, emotion, confidence):
        """Apply temporal smoothing to reduce flickering"""
        if confidence < self.confidence_threshold:
            return None
        
        buffer = self.tracked_faces[face_id]['emotion_buffer']
        buffer.append((emotion, confidence))
        
        if len(buffer) < 3:
            return emotion
        
        # Count emotions with weighted confidence
        emotion_scores = defaultdict(float)
        for emo, conf in buffer:
            emotion_scores[emo] += conf
        
        # Return most confident emotion
        smoothed_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0]
        return smoothed_emotion
    
    def _update_emotion_tracking(self, emotion, timestamp):
        """Update emotion duration tracking"""
        if emotion != self.current_emotion:
            # End previous emotion segment
            if self.current_emotion is not None:
                duration = (timestamp - self.current_emotion_start).total_seconds()
                self.emotion_durations[self.current_emotion] += duration
                self.emotion_segments.append({
                    'start': self.current_emotion_start,
                    'end': timestamp,
                    'emotion': self.current_emotion,
                    'duration': duration
                })
            
            # Start new emotion segment
            self.current_emotion = emotion
            self.current_emotion_start = timestamp
        
        # Record data point
        self.emotion_history.append({
            'timestamp': timestamp,
            'emotion': emotion,
            'elapsed_seconds': (timestamp - self.session_start).total_seconds()
        })
    
    def run(self, output_prefix="emotion_session"):
        """Run emotion detection with real-time tracking"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Cannot open webcam")
            return
        
        print("=" * 60)
        print("EMOTION TRACKER WITH DATA EXPORT")
        print("=" * 60)
        print("Controls:")
        print("  'q' - Quit and export data")
        print("  's' - Save current snapshot")
        print("=" * 60)
        
        frame_count = 0
        analysis_interval = 5  # Analyze every N frames for performance
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to read frame.")
                    break
                
                frame_count += 1
                current_time = datetime.now()
                
                # Clear occupied regions for this frame
                self.occupied_regions = []
                
                # Person detection with YOLO
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.yolo_model(frame_rgb, verbose=False)
                
                # Cleanup old tracked faces
                self._cleanup_lost_faces()
                
                detected_emotions = []
                
                for result in results:
                    for box in result.boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        
                        # Only process persons with high confidence
                        if cls != 0 or conf < 0.5:
                            continue
                        
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        person_roi = frame[y1:y2, x1:x2]
                        
                        if person_roi.size == 0:
                            continue
                        
                        # Face detection in person ROI
                        gray = cv2.cvtColor(person_roi, cv2.COLOR_BGR2GRAY)
                        faces = self.face_cascade.detectMultiScale(
                            gray, 
                            scaleFactor=1.1, 
                            minNeighbors=5,
                            minSize=(30, 30)
                        )
                        
                        for (fx, fy, fw, fh) in faces:
                            face_x1, face_y1 = x1 + fx, y1 + fy
                            face_x2, face_y2 = face_x1 + fw, face_y1 + fh
                            
                            face_box = (face_x1, face_y1, face_x2, face_y2)
                            face_id = self._match_face(face_box)
                            
                            face_roi = frame[face_y1:face_y2, face_x1:face_x2]
                            if face_roi.size == 0:
                                continue
                            
                            # Analyze emotion at intervals
                            emotion = None
                            if frame_count % analysis_interval == 0:
                                raw_emotion, confidence = self.detect_emotion(face_roi)
                                if raw_emotion:
                                    emotion = self._smooth_emotion(face_id, raw_emotion, confidence)
                            else:
                                # Use last known emotion from buffer
                                buffer = self.tracked_faces[face_id]['emotion_buffer']
                                if buffer:
                                    emotion = buffer[-1][0]
                            
                            if emotion:
                                detected_emotions.append(emotion)
                                color = self.emotion_colors.get(emotion, (255, 255, 255))
                                
                                # Draw face rectangle
                                cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), color, 4)
                                
                                # Calculate label size
                                label = f"Face {face_id}: {emotion}"
                                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
                                
                                # Find non-overlapping position
                                label_x, label_y = self._find_non_overlapping_position(
                                    face_x1, face_y1, face_x2, face_y2, tw, th + 15
                                )
                                
                                # Draw label background
                                cv2.rectangle(frame, (label_x, label_y), 
                                            (label_x + tw, label_y + th + 15), color, -1)
                                
                                # Add black outline for better visibility
                                cv2.rectangle(frame, (label_x, label_y), 
                                            (label_x + tw, label_y + th + 15), (0, 0, 0), 2)
                                
                                # Draw text
                                cv2.putText(frame, label, (label_x, label_y + th + 5),
                                          cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
                                
                                # Mark this region as occupied
                                self.occupied_regions.append((label_x, label_y, tw, th + 15))
                
                # Update primary emotion tracking (use most common detected emotion)
                if detected_emotions:
                    primary_emotion = max(set(detected_emotions), key=detected_emotions.count)
                    self._update_emotion_tracking(primary_emotion, current_time)
                
                # Display session info
                elapsed = (current_time - self.session_start).total_seconds()
                info_y = 40
                cv2.putText(frame, f"Session: {int(elapsed)}s", (10, info_y),
                          cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
                
                if self.current_emotion:
                    info_y += 45
                    emotion_duration = (current_time - self.current_emotion_start).total_seconds()
                    color = self.emotion_colors.get(self.current_emotion, (255, 255, 255))
                    cv2.putText(frame, f"Current: {self.current_emotion} ({emotion_duration:.1f}s)", 
                              (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                
                # Display emotion summary
                info_y += 55
                cv2.putText(frame, "Emotion Durations:", (10, info_y),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 3)
                
                for emotion, duration in sorted(self.emotion_durations.items(), 
                                               key=lambda x: x[1], reverse=True):
                    info_y += 35
                    color = self.emotion_colors.get(emotion, (255, 255, 255))
                    cv2.putText(frame, f"{emotion}: {duration:.1f}s", (10, info_y),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                cv2.imshow("Emotion Tracker", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    snapshot_path = self.output_dir / f"{output_prefix}_snapshot_{frame_count}.jpg"
                    cv2.imwrite(str(snapshot_path), frame)
                    print(f"Snapshot saved: {snapshot_path}")
        
        finally:
            # Finalize current emotion
            if self.current_emotion is not None:
                final_time = datetime.now()
                duration = (final_time - self.current_emotion_start).total_seconds()
                self.emotion_durations[self.current_emotion] += duration
                self.emotion_segments.append({
                    'start': self.current_emotion_start,
                    'end': final_time,
                    'emotion': self.current_emotion,
                    'duration': duration
                })
            
            cap.release()
            cv2.destroyAllWindows()
            
            # Export all data
            self.export_data(output_prefix)
    
    def export_data(self, prefix="emotion_session"):
        """Export emotion data to multiple formats"""
        timestamp_str = self.session_start.strftime("%Y%m%d_%H%M%S")
        
        # Export CSV
        csv_path = self.output_dir / f"{prefix}_{timestamp_str}.csv"
        self._export_csv(csv_path)
        
        # Export JSON
        json_path = self.output_dir / f"{prefix}_{timestamp_str}.json"
        self._export_json(json_path)
        
        # Export SVG visualization
        svg_path = self.output_dir / f"{prefix}_{timestamp_str}.svg"
        self._export_svg(svg_path)
        
        # Print summary
        self._print_summary()
        
        print("\n" + "=" * 60)
        print("DATA EXPORTED SUCCESSFULLY")
        print("=" * 60)
        print(f"CSV:  {csv_path}")
        print(f"JSON: {json_path}")
        print(f"SVG:  {svg_path}")
        print("=" * 60)
    
    def _export_csv(self, path):
        """Export emotion segments to CSV"""
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Start Time', 'End Time', 'Emotion', 'Duration (seconds)'])
            
            for segment in self.emotion_segments:
                writer.writerow([
                    segment['start'].strftime('%Y-%m-%d %H:%M:%S.%f'),
                    segment['end'].strftime('%Y-%m-%d %H:%M:%S.%f'),
                    segment['emotion'],
                    f"{segment['duration']:.2f}"
                ])
    
    def _export_json(self, path):
        """Export complete session data to JSON"""
        session_data = {
            'session_start': self.session_start.isoformat(),
            'session_end': datetime.now().isoformat(),
            'total_duration': (datetime.now() - self.session_start).total_seconds(),
            'emotion_durations': dict(self.emotion_durations),
            'segments': [
                {
                    'start': seg['start'].isoformat(),
                    'end': seg['end'].isoformat(),
                    'emotion': seg['emotion'],
                    'duration': seg['duration']
                }
                for seg in self.emotion_segments
            ],
            'statistics': {
                'total_segments': len(self.emotion_segments),
                'dominant_emotion': max(self.emotion_durations.items(), 
                                       key=lambda x: x[1])[0] if self.emotion_durations else None,
                'emotion_percentages': {
                    emotion: (duration / sum(self.emotion_durations.values()) * 100)
                    for emotion, duration in self.emotion_durations.items()
                } if self.emotion_durations else {}
            }
        }
        
        with open(path, 'w') as f:
            json.dump(session_data, f, indent=2)
    
    def _export_svg(self, path):
        """Create SVG timeline visualization"""
        if not self.emotion_segments:
            print("No emotion data to visualize")
            return
        
        # SVG dimensions
        width = 1200
        height = 600
        margin = 60
        timeline_height = 100
        
        # Calculate time range
        total_duration = (self.emotion_segments[-1]['end'] - 
                         self.emotion_segments[0]['start']).total_seconds()
        
        svg_lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">',
            '<defs>',
            '<style>',
            '.emotion-segment { stroke: #000; stroke-width: 1; }',
            '.emotion-label { font-family: Arial, sans-serif; font-size: 12px; fill: #fff; }',
            '.time-label { font-family: Arial, sans-serif; font-size: 10px; fill: #333; }',
            '.title { font-family: Arial, sans-serif; font-size: 18px; font-weight: bold; fill: #333; }',
            '.legend-text { font-family: Arial, sans-serif; font-size: 12px; fill: #333; }',
            '</style>',
            '</defs>',
            
            # Background
            f'<rect width="{width}" height="{height}" fill="#f5f5f5"/>',
            
            # Title
            f'<text x="{width/2}" y="30" text-anchor="middle" class="title">',
            'Emotion Timeline Analysis</text>',
        ]
        
        # Timeline
        timeline_y = margin + 20
        timeline_width = width - 2 * margin
        
        # Draw segments
        for segment in self.emotion_segments:
            start_offset = (segment['start'] - self.emotion_segments[0]['start']).total_seconds()
            duration = segment['duration']
            
            x = margin + (start_offset / total_duration) * timeline_width
            w = (duration / total_duration) * timeline_width
            
            # Get color for emotion
            color = self.emotion_colors.get(segment['emotion'], (128, 128, 128))
            hex_color = f"#{color[2]:02x}{color[1]:02x}{color[0]:02x}"
            
            svg_lines.extend([
                f'<rect x="{x}" y="{timeline_y}" width="{w}" height="{timeline_height}" ',
                f'fill="{hex_color}" class="emotion-segment"/>',
            ])
            
            # Add label if segment is wide enough
            if w > 40:
                label_x = x + w / 2
                label_y = timeline_y + timeline_height / 2
                svg_lines.append(
                    f'<text x="{label_x}" y="{label_y}" text-anchor="middle" '
                    f'alignment-baseline="middle" class="emotion-label">'
                    f'{segment["emotion"]}</text>'
                )
        
        # Time axis
        axis_y = timeline_y + timeline_height + 10
        num_markers = 10
        for i in range(num_markers + 1):
            time_seconds = (total_duration / num_markers) * i
            x = margin + (i / num_markers) * timeline_width
            
            svg_lines.extend([
                f'<line x1="{x}" y1="{timeline_y + timeline_height}" x2="{x}" y2="{axis_y}" ',
                'stroke="#999" stroke-width="1"/>',
                f'<text x="{x}" y="{axis_y + 15}" text-anchor="middle" class="time-label">',
                f'{int(time_seconds)}s</text>',
            ])
        
        # Legend
        legend_y = timeline_y + timeline_height + 60
        legend_x = margin
        
        svg_lines.append('<text x="{}" y="{}" class="title">Legend:</text>'.format(
            legend_x, legend_y - 10))
        
        emotions_sorted = sorted(self.emotion_durations.items(), key=lambda x: x[1], reverse=True)
        col_width = 150
        row_height = 25
        
        for idx, (emotion, duration) in enumerate(emotions_sorted):
            col = idx % 4
            row = idx // 4
            x = legend_x + col * col_width
            y = legend_y + row * row_height
            
            color = self.emotion_colors.get(emotion, (128, 128, 128))
            hex_color = f"#{color[2]:02x}{color[1]:02x}{color[0]:02x}"
            
            svg_lines.extend([
                f'<rect x="{x}" y="{y}" width="20" height="15" fill="{hex_color}" stroke="#000"/>',
                f'<text x="{x + 25}" y="{y + 12}" class="legend-text">',
                f'{emotion}: {duration:.1f}s ({duration/total_duration*100:.1f}%)</text>',
            ])
        
        # Statistics
        stats_y = legend_y + ((len(emotions_sorted) - 1) // 4 + 1) * row_height + 40
        
        if emotions_sorted:
            dominant = emotions_sorted[0]
            svg_lines.extend([
                f'<text x="{margin}" y="{stats_y}" class="legend-text">',
                f'Total Duration: {total_duration:.1f}s | ',
                f'Dominant Emotion: {dominant[0].title()} ({dominant[1]/total_duration*100:.1f}%) | ',
                f'Segments: {len(self.emotion_segments)}</text>',
            ])
        
        svg_lines.append('</svg>')
        
        with open(path, 'w') as f:
            f.write('\n'.join(svg_lines))
    
    def _print_summary(self):
        """Print session summary to console"""
        print("\n" + "=" * 60)
        print("SESSION SUMMARY")
        print("=" * 60)
        
        total_time = sum(self.emotion_durations.values())
        print(f"Total Duration: {total_time:.2f} seconds")
        print(f"Number of Segments: {len(self.emotion_segments)}")
        print(f"\nEmotion Breakdown:")
        print("-" * 60)
        
        for emotion, duration in sorted(self.emotion_durations.items(), 
                                       key=lambda x: x[1], reverse=True):
            percentage = (duration / total_time * 100) if total_time > 0 else 0
            bar_length = int(percentage / 2)
            bar = "█" * bar_length
            print(f"{emotion:10s} | {bar:50s} | {duration:6.2f}s ({percentage:5.1f}%)")


if __name__ == "__main__":
    # Create tracker with optimized parameters
    tracker = EmotionTracker(
        smoothing_window=7,  # Smooth over 7 frames
        confidence_threshold=0.5  # Minimum confidence to accept emotion
    )
    
    # Run tracking session
    tracker.run(output_prefix="emotion_session")