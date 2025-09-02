import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import csv
import os

# Load YOLO model
net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Initialize variables
ball_positions = []
predicted_trajectory = []
anomaly_scores = []
frame_logs = []

# Create directories for exported frames
os.makedirs('frames_out', exist_ok=True)
os.makedirs('frames_wrong', exist_ok=True)

cap = cv2.VideoCapture('3.mp4')
frame_number = 0

# Setup video writer to save full-size output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
output_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out_video = cv2.VideoWriter('lbw_output_fullsize.mp4', fourcc, cap.get(cv2.CAP_PROP_FPS), (output_width, output_height))

while cap.isOpened():
    ret, original_frame = cap.read()
    if not ret:
        break

    frame_number += 1

    if frame_number % 2 != 0:
        continue

    frame = original_frame.copy()
    small_frame = cv2.resize(frame, None, fx=0.5, fy=0.5)

    blob = cv2.dnn.blobFromImage(small_frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids, confidences, boxes = [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                center_x = int(detection[0] * small_frame.shape[1])
                center_y = int(detection[1] * small_frame.shape[0])
                w = int(detection[2] * small_frame.shape[1])
                h = int(detection[3] * small_frame.shape[0])
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    player_box = None
    ball_detected = False
    ball_center = None

    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            class_id = class_ids[i]
            x *= 2
            y *= 2
            w *= 2
            h *= 2
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

            if class_id == 0:
                player_box = (x, y, w, h)

            if class_id == 32:
                ball_center = (x + w // 2, y + h // 2)
                ball_positions.append(ball_center)
                ball_detected = True
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Predict trajectory
    if len(ball_positions) >= 2:
        model = LinearRegression()
        X = np.array([pos[0] for pos in ball_positions]).reshape(-1, 1)
        Y = np.array([pos[1] for pos in ball_positions])
        model.fit(X, Y)
        next_x = ball_positions[-1][0] + 1
        predicted_y = model.predict([[next_x]])
        predicted_position = (next_x, int(predicted_y[0]))
        predicted_trajectory.append(predicted_position)

        for i in range(1, len(predicted_trajectory)):
            cv2.line(frame, predicted_trajectory[i - 1], predicted_trajectory[i], (0, 0, 255), 2)

    # Define stumps area
    stumps_box = (300, 370, 340, 450)

    # Simulated umpire decision
    umpire_decision = "OUT" if 150 < frame_number < 200 else "NOT OUT"

    # LBW decision logic
    impact_detected = False
    trajectory_hits_stumps = False

    if player_box and ball_center:
        px, py, pw, ph = player_box
        bx, by = ball_center

        if px < bx < px + pw and py < by < py + ph:
            impact_detected = True
            cv2.putText(frame, "Ball Hit Player", (bx, by - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    for pt in predicted_trajectory:
        if stumps_box[0] < pt[0] < stumps_box[2] and stumps_box[1] < pt[1] < stumps_box[3]:
            trajectory_hits_stumps = True
            break

    engine_decision = "OUT" if impact_detected and trajectory_hits_stumps else "NOT OUT"
    cv2.putText(frame, f"LBW Engine: {engine_decision}", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(frame, f"Umpire Decision: {umpire_decision}", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    umpire_verdict = "RIGHT" if engine_decision == umpire_decision else "WRONG"
    if umpire_verdict == "RIGHT":
        cv2.putText(frame, "Umpire was RIGHT", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Umpire was WRONG", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    anomaly_score = 0
    if ball_detected and predicted_trajectory:
        anomaly_score = np.linalg.norm(np.array(ball_positions[-1]) - np.array(predicted_trajectory[-1]))
        anomaly_scores.append(anomaly_score)

    frame_logs.append({
        'frame_number': frame_number,
        'ball_detected': ball_detected,
        'impact_detected': impact_detected,
        'trajectory_hits_stumps': trajectory_hits_stumps,
        'engine_decision': engine_decision,
        'umpire_decision': umpire_decision,
        'umpire_verdict': umpire_verdict,
        'anomaly_score': round(anomaly_score, 2)
    })

    # Export key frames
    if engine_decision == "OUT":
        cv2.imwrite(f"frames_out/frame_{frame_number}.jpg", frame)
    if umpire_verdict == "WRONG":
        cv2.imwrite(f"frames_wrong/frame_{frame_number}.jpg", frame)

    out_video.write(frame)
    cv2.imshow('Cricket LBW Detection', frame)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
out_video.release()

# Hold the last frame until key press
print("\n✅ Processing complete. Press any key to close the window.")
while True:
    if cv2.waitKey(0) & 0xFF != 255:
        break
cv2.destroyAllWindows()

# Export to CSV
with open('lbw_decisions.csv', 'w', newline='') as csvfile:
    fieldnames = ['frame_number', 'ball_detected', 'impact_detected', 'trajectory_hits_stumps',
                  'engine_decision', 'umpire_decision', 'umpire_verdict', 'anomaly_score']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(frame_logs)

# Plotting
if ball_positions:
    actual_x = [pos[0] for pos in ball_positions]
    actual_y = [pos[1] for pos in ball_positions]
    plt.figure(figsize=(10, 6))
    plt.scatter(actual_x, actual_y, label="Actual Ball Position", color='g', marker='o', s=20)
    predicted_x = [pos[0] for pos in predicted_trajectory]
    predicted_y = [pos[1] for pos in predicted_trajectory]
    plt.plot(predicted_x, predicted_y, label="Predicted Trajectory", color='r', linestyle='--')
    plt.legend()
    plt.title("Ball Trajectory")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(anomaly_scores, label="Anomaly Scores", color='b')
    plt.axhline(y=20, color='r', linestyle='--', label='Anomaly Threshold')
    plt.title("Anomaly Detection")
    plt.xlabel("Frame (processed)")
    plt.ylabel("Anomaly Score")
    plt.legend()
    plt.show()