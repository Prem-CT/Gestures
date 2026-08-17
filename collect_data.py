import os
import json
import time
import cv2
import numpy as np
import mediapipe as mp

# Path for exported data, numpy arrays
DATA_PATH = os.path.join('data')

# Load gestures config
with open('gestures.json', 'r') as f:
    GESTURES = json.load(f)

# Create folders for each gesture
for gesture in GESTURES.keys():
    os.makedirs(os.path.join(DATA_PATH, gesture), exist_ok=True)

# MediaPipe drawing and holistic model setup
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks(results):
    """
    Extracts all landmarks (pose, left hand, right hand, face) and flattens them.
    Returns a numpy array of shape (1629,)
    """
    pose = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33 * 3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468 * 3)
    return np.concatenate([pose, lh, rh, face])

def get_sample_count(gesture_name):
    """Returns the number of saved .npy files for a given gesture."""
    folder = os.path.join(DATA_PATH, gesture_name)
    if os.path.exists(folder):
        return len([name for name in os.listdir(folder) if name.endswith('.npy')])
    return 0

def draw_styled_landmarks(image, results):
    # Draw face connections
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            image, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
            mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
        )
    # Draw pose connections
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
        )
    # Draw left hand connections
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
        )
    # Draw right hand connections
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
        )

def main():
    cap = cv2.VideoCapture(0)
    
    # Check if camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open webcam. Make sure your camera is connected and not in use by another app.")
        return

    # Map keys to gesture names
    keys_to_gestures = {str(i+1): name for i, name in enumerate(GESTURES.keys())}
    
    print("\n--- GESTURE DATA COLLECTOR ---")
    print("Instructions:")
    for key, val in keys_to_gestures.items():
        print(f"Press [{key}] to record: {val} (Current samples: {get_sample_count(val)})")
    print("Press [q] to exit.\n")

    # Set up MediaPipe model
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        recording = False
        recording_gesture = ""
        sequence = []
        countdown_start = 0
        countdown_secs = 2  # 2 seconds countdown before recording starts
        frame_count = 0
        max_frames = 30  # 30 frames per sequence
        status_text = "Idle"
        status_color = (0, 255, 0) # Green for Idle

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            # Flip the image horizontally for a later selfie-view display, and convert BGR to RGB
            image = cv2.flip(frame, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Make detection
            image_rgb.flags.writeable = False
            results = holistic.process(image_rgb)
            image_rgb.flags.writeable = True

            # Draw landmarks on the image for visual feedback
            draw_styled_landmarks(image, results)

            current_time = time.time()

            # Handle states: Countdown, Recording, Idle
            if recording:
                # 1. Countdown state
                if current_time - countdown_start < countdown_secs:
                    seconds_left = int(countdown_secs - (current_time - countdown_start)) + 1
                    status_text = f"Get ready! Starting in {seconds_left}..."
                    status_color = (0, 165, 255) # Orange
                # 2. Recording state
                else:
                    status_text = f"RECORDING {recording_gesture} (Frame {frame_count}/{max_frames})"
                    status_color = (0, 0, 255) # Red
                    
                    # Extract and append landmarks
                    landmarks = extract_landmarks(results)
                    sequence.append(landmarks)
                    frame_count += 1
                    
                    # Completed recording of the sequence
                    if frame_count >= max_frames:
                        recording = False
                        # Save sequence
                        timestamp = int(time.time() * 1000)
                        save_path = os.path.join(DATA_PATH, recording_gesture, f"seq_{timestamp}.npy")
                        np.save(save_path, np.array(sequence))
                        print(f"Saved {save_path}. Total samples: {get_sample_count(recording_gesture)}")
                        sequence = []
                        frame_count = 0
                        status_text = f"Saved {recording_gesture}!"
                        status_color = (255, 255, 0) # Cyan
            else:
                # If not recording, we are in Idle state
                if status_text.startswith("Saved") and (current_time - countdown_start > countdown_secs + 1.5):
                    status_text = "Idle"
                    status_color = (0, 255, 0)

            # Draw status on the frame
            # Black shadow for readability
            cv2.putText(image, status_text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(image, status_text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)
            
            # Draw HUD with keys info
            y_offset = 80
            cv2.putText(image, "Press key to record (30 frames):", (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(image, "Press key to record (30 frames):", (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            for k, val in keys_to_gestures.items():
                y_offset += 25
                count = get_sample_count(val)
                txt = f"[{k}] {val} (count: {count})"
                cv2.putText(image, txt, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(image, txt, (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1, cv2.LINE_AA)

            # Display the image
            cv2.imshow('Sign Language Data Collector', image)

            # Process key presses
            key = cv2.waitKey(10) & 0xFF
            if key == ord('q'):
                break
            elif chr(key) in keys_to_gestures and not recording:
                recording_gesture = keys_to_gestures[chr(key)]
                recording = True
                frame_count = 0
                sequence = []
                countdown_start = time.time()

        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
