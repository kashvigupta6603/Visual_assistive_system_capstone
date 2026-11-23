from vision.camera import Camera
from vision.apriltag_detector import AprilTagDetector


def main():

    detector = AprilTagDetector()

    with Camera() as camera:

        while True:

            frame = camera.read()

            detections = detector.detect(frame)

            detector.draw(frame, detections)

            ids = detector.tag_ids(detections)

            if ids:
                print("Detected:", ids)

            camera.show(frame)

            if camera.key_pressed() == ord("q"):
                break


if __name__ == "__main__":
    main()