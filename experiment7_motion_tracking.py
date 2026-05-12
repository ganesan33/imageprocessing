import cv2
import numpy as np


def main():
    video_path = "t1.mp4"

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video")
        return

    ret, first_frame = cap.read()

    if not ret:
        print("Error reading frame")
        return

    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.GaussianBlur(prev_gray, (15, 15), 0)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (15, 15), 0)

        frame_diff = cv2.absdiff(prev_gray, gray)

        thresh = cv2.threshold(frame_diff, 15, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=3)

        contours, _ = cv2.findContours(
            thresh.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        motion_detected = False

        for contour in contours:
            area = cv2.contourArea(contour)

            if area > 200:
                motion_detected = True

                x, y, w, h = cv2.boundingRect(contour)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    3,
                )

        status = "MOTION DETECTED" if motion_detected else "No Motion"

        color = (0, 255, 0) if motion_detected else (0, 0, 255)

        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
        )

        cv2.imshow("Motion Tracking", frame)
        cv2.imshow("Frame Difference", frame_diff)
        cv2.imshow("Threshold", thresh)

        prev_gray = gray

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
