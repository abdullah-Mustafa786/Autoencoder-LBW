import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.optimizers import Adam

# Step 1: Load the video and extract frames
def extract_frames_from_video(video_path):
    video_capture = cv2.VideoCapture(video_path)
    frames = []
    
    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Convert to grayscale
        frame = cv2.resize(frame, (128, 128))  # Resize to 128x128
        frames.append(frame)
    
    video_capture.release()
    frames = np.array(frames)
    frames = frames.astype('float32') / 255.0  # Normalize the pixel values
    return frames

# Step 2: Build the Autoencoder Model
def build_autoencoder(input_shape):
    input_img = Input(shape=input_shape)
    
    # Encoder
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2), padding='same')(x)
    
    # Decoder
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    
    decoded = Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
    
    autoencoder = Model(input_img, decoded)
    autoencoder.compile(optimizer=Adam(), loss='binary_crossentropy')
    
    return autoencoder

# Step 3: Train the Autoencoder
def train_autoencoder(frames):
    frames = frames.reshape((frames.shape[0], frames.shape[1], frames.shape[2], 1))  # Add channel dimension
    autoencoder = build_autoencoder((frames.shape[1], frames.shape[2], 1))
    autoencoder.summary()
    
    # Train the autoencoder on normal frames (no anomalies)
    autoencoder.fit(frames, frames, epochs=50, batch_size=32, shuffle=True)
    return autoencoder

# Step 4: Anomaly Detection
def detect_anomaly(autoencoder, frames, threshold=0.01):
    frames = frames.reshape((frames.shape[0], frames.shape[1], frames.shape[2], 1))  # Add channel dimension
    reconstructed_frames = autoencoder.predict(frames)
    
    # Calculate the reconstruction error
    mse = np.mean(np.square(frames - reconstructed_frames), axis=(1, 2, 3))  # Mean squared error per frame
    
    # Identify anomalies where the error exceeds the threshold
    anomalies = mse > threshold
    return anomalies

# Step 5: Main function to detect LBW anomalies
def main(video_path):
    frames = extract_frames_from_video(video_path)
    autoencoder = train_autoencoder(frames)
    
    anomalies = detect_anomaly(autoencoder, frames, threshold=0.01)
    
    # Output anomaly frames
    print(f"Detected anomalies: {np.sum(anomalies)} frames are anomalous.")
    
    # Optionally, visualize frames with anomalies
    video_capture = cv2.VideoCapture(video_path)
    frame_idx = 0
    
    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            break
        
        if anomalies[frame_idx]:
            cv2.putText(frame, "Anomaly Detected", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Video", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        frame_idx += 1
    
    video_capture.release()
    cv2.destroyAllWindows()

# Example usage
if __name__ == '__main__':
    video_path = 'cricket_video.mp4'  # Path to your video file
    main(video_path)
