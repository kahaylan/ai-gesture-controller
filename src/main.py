import cv2 # OpenCV for webcam access and drawing
import mediapipe as mp # MediaPipe for hand tracking
from mediapipe.tasks import python # MediaPipe Tasks API for loading the hand landmarker model
from mediapipe.tasks.python import vision # Vision module for hand landmarker options and results
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

def get_volume_controller():
    device = AudioUtilities.GetSpeakers()
    return device.EndpointVolume

def main():
    # --- Load the model file (this is the trained neural network) ---
    base_options = python.BaseOptions(model_asset_path="models/hand_landmarker.task")

    # --- Configure the hand landmarker ---
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
    )

    # --- Create the detector (the "AI" object) ---
    detector = vision.HandLandmarker.create_from_options(options)

    volume = get_volume_controller()

    # Windows volume is set in dB range (min..max). We'll map our 0..1 to that.
    vol_min, vol_max, _ = volume.GetVolumeRange()  # e.g. (-65.25, 0.0, step)

    # Calibration values for pinch distance (in pixels).
    # You'll tune these after you run it once.
    min_dist = 20   # pinch (fingers close)
    max_dist = 180  # fingers far apart

    
    # --- Open webcam ---
    cap = cv2.VideoCapture(0) # 0 is the default webcam
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    smoothed_distance = None
    alpha = 0.2  # smoothing strength (0.1 smoother, 0.3 more responsive)

    pinch_threshold = 20  # distance threshold for pinch gesture (tune this based on your camera and setup)
    pinch_on = False   # state variable to track if pinch is currently active
    cooldown_frames = 0 # cooldown counter to prevent multiple rapid toggles of pinch state
    cooldown_after_click = 10  # number of frames to wait after detecting a pinch before allowing another pinch detection
    while True:
        ret, frame = cap.read() # Read a frame from the webcam
        if not ret: # If we couldn't read a frame, exit the loop(ret = true or false if we could read the frame or not)
            print("Error: Could not read frame.")
            break

        # Mirror view (feels natural)
        frame = cv2.flip(frame, 1) # Flip horizontally (1 means horizontal flip)

        # MediaPipe expects RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # Convert from BGR (OpenCV default) to RGB (MediaPipe expects this format)

        # Wrap the numpy image as a MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame) # Create a MediaPipe Image object from the RGB frame. The image format is set to SRGB, which is the standard color space for images. The data parameter takes the actual pixel data from the RGB frame.

        # Run inference
        result = detector.detect(mp_image) # Run the hand landmarker model on the input image and get the results. The detect method processes the image and returns a result object that contains information about detected hand landmarks.

        # Draw landmarks manually as green dots
        if result.hand_landmarks: # If any hand landmarks were detected, we proceed to draw them on the original frame. The result.hand_landmarks is a list of detected hand landmarks, where each hand's landmarks are represented as a list of normalized coordinates (x, y) in the range [0, 1].
            h, w, _ = frame.shape # Get the height and width of the original frame. This is necessary to convert the normalized landmark coordinates to pixel coordinates for drawing.
            hand_landmarks = result.hand_landmarks[0]
            # 1) Draw all landmarks (green dots)
            for lm in hand_landmarks:
                x, y = int(lm.x * w), int(lm.y * h) # Convert the normalized coordinates (lm.x, lm.y) to pixel coordinates by multiplying by the width and height of the frame. The int() function is used to convert the resulting floating-point values to integers, which are required for drawing functions in OpenCV.
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1) # Draw a green circle at the calculated pixel coordinates (x, y) on the original frame. The circle has a radius of 5 pixels and is filled (indicated by -1). The color (0, 255, 0) represents green in BGR format.
        
            # 2) Get thumb tip + index tip ONCE per hand
            thumb_tip = hand_landmarks[4]
            index_tip = hand_landmarks[8]

            # 3) Convert normalized coords (0-1) to pixel coords
            thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
            index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)

            # 4) Draw thumb/index highlights + line (red)
            cv2.circle(frame, (thumb_x, thumb_y), 8, (0, 0, 255), -1)
            cv2.circle(frame, (index_x, index_y), 8, (0, 0, 255), -1)
            cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), (0, 0, 255), 3)

            # 5) Raw distance
            distance = ((thumb_x - index_x) ** 2 + (thumb_y - index_y) ** 2) ** 0.5 # Calculate the Euclidean distance between the thumb tip and index finger tip using the pixel coordinates. The formula used is the square root of the sum of the squared differences in x and y coordinates. This distance can be used as a measure of how close the thumb and index finger are to each other, which can be useful for gesture recognition or other applications.

            # 6) Smooth the distance (EMA)
            if smoothed_distance is None:
                smoothed_distance = distance
            else:
                smoothed_distance = alpha * distance + (1 - alpha) * smoothed_distance # Update the smoothed distance using an Exponential Moving Average (EMA) formula. The alpha parameter controls the smoothing strength, where a lower alpha results in smoother but less responsive values, and a higher alpha results in more responsive but less smooth values. The new smoothed distance is calculated as a weighted average of the current raw distance and the previous smoothed distance. This helps to reduce noise and fluctuations in the distance measurement, providing a more stable value for gesture recognition or other applications.
            
            # 6.5) Map distance to volume and set volume
            # Convert smoothed_distance into 0..1
            # clamp to [min_dist, max_dist]
            d = smoothed_distance
            if d < min_dist:
                d = min_dist
            if d > max_dist:
                d = max_dist
            # Normalize: min_dist -> 0.0, max_dist -> 1.0
            norm = (d - min_dist) / (max_dist - min_dist)
            # Map 0..1 to Windows dB range
            vol_db = vol_min + norm * (vol_max - vol_min) # Map the normalized distance (norm) to the Windows volume range in decibels (dB). The formula takes the minimum volume level (vol_min) and adds the product of the normalized distance and the difference between the maximum and minimum volume levels (vol_max - vol_min). This effectively scales the normalized distance to fit within the range of volume levels supported by Windows, allowing us to control the system volume based on the distance between the thumb and index finger.
            # Set master volume (dB)
            volume.SetMasterVolumeLevel(vol_db, None)

            # Optional UI
            cv2.putText(frame, f"Volume: {int(norm*100)}%", (30, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
            
            # 7) Pinch detection with cooldown
            if cooldown_frames > 0:
                cooldown_frames -= 1

            is_pinch = smoothed_distance < pinch_threshold

            # Optional: “edge detect” pinch (only trigger when it first becomes pinch)
            pinch_triggered = False
            if is_pinch and (not pinch_on) and cooldown_frames == 0:
                pinch_triggered = True
                cooldown_frames = cooldown_after_click

            pinch_on = is_pinch

            # Display distance
            cv2.putText(
                frame,
                f"Raw: {int(distance)}  Smooth: {int(smoothed_distance)}", # The text to be displayed on the frame, showing both the raw distance and the smoothed distance between the thumb and index finger. The int() function is used to convert the distance values to integers for cleaner display.
                (30, 50), # Position of the text on the frame (x=50, y=50). This specifies where the top-left corner of the text will be placed on the image.
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9, # Font scale (size of the text)
                (0, 0, 255),
                2)    # Thickness of the text (2 pixels). The color (0, 0, 255) represents red in BGR format. This will make the distance value appear in red on the frame.        
            
            status = "PINCH" if pinch_on else "OPEN"
            cv2.putText(
                frame,
                f"Status: {status}",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )

            if pinch_triggered:
                cv2.putText(
                    frame,
                    "PINCH TRIGGERED!",
                    (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                )    
        cv2.imshow("Hand Tracking (MediaPipe Tasks)", frame) # Display the original frame with the drawn landmarks in a window titled "Hand Tracking (MediaPipe Tasks)". The imshow function creates a window and shows the processed frame in it.

        if cv2.waitKey(1) & 0xFF == ord("q"): # Wait for 1 millisecond for a key press and check if the 'q' key was pressed. If the user presses 'q', we break out of the loop and end the program. The waitKey function returns a 32-bit integer representing the key that was pressed, and we use a bitwise AND operation with 0xFF to get the lower 8 bits, which correspond to the ASCII value of the key. The ord("q") function returns the ASCII value of 'q', so if they match, we exit the loop.
            break

    cap.release() # Release the webcam resource to free it up for other applications. This is important to prevent resource leaks and ensure that the webcam can be accessed again in the future.
    cv2.destroyAllWindows() # Close all OpenCV windows that were opened during the program. This is a cleanup step to ensure that no windows remain open after the program has finished running.


if __name__ == "__main__": # This line checks if the script is being run directly (as the main program) rather than imported as a module in another script. If this condition is true, it calls the main() function to start the hand tracking application.
    main()