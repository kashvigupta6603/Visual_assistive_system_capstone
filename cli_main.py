"""
main.py

Application entry point.
"""

from application.navigation_controller import NavigationController


def main():

    controller = NavigationController(
        campus="TIET",
        building="csed",
    )

    controller.run()


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nInterrupted by user.")