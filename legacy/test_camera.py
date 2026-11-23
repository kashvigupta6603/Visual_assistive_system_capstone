from vision.camera import Camera


def main():

    with Camera() as camera:

        while True:

            frame = camera.read()

            camera.show(frame)

            if camera.key_pressed() == ord("q"):
                break


if __name__ == "__main__":
    main()