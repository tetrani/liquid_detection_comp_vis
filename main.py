
import cv2
import depthai as dai
import numpy as np
from pathlib import Path
from datetime import datetime
import time

PROJECT_FOLDER = Path(__file__).resolve().parent
IMAGE_FOLDER = PROJECT_FOLDER / "bottle_images"

IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)

FULL_HEIGHT_MM = 185.0
TARGET_HEIGHT_MM = 185.0
MINIMUM_FILL = 98.0
MAXIMUM_FILL = 102.0

FRAME_SIZE = (640, 480)
INSPECTION_INTERVAL_SECONDS = 5.0

SHOW_DEBUG = False


def inspect_frame(image):
    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 110)

    inspection = image.copy()

    bottle_mask = np.zeros(
        (height, width), dtype=np.uint8
    )

    masked_edges = np.zeros(
        (height, width), dtype=np.uint8
    )

    status = "INSPECTION ERROR"
    reason = "Bottle not detected"

    liquid_height_mm = None
    fill_percentage = None

    sobel_x = cv2.Sobel(
        blurred, cv2.CV_32F,
        1, 0, ksize=3
    )

    vertical_strength = cv2.GaussianBlur(
        np.abs(sobel_x), (5, 5), 0
    )

    search_left = int(width * 0.15)
    search_right = int(width * 0.85)

    search_top = int(height * 0.10)
    search_bottom = int(height * 0.95)

    column_strength = np.sum(
        vertical_strength[
            search_top:search_bottom, :
        ],
        axis=0,
        dtype=np.float32
    )

    column_strength[:search_left] = 0
    column_strength[search_right:] = 0

    column_strength = cv2.GaussianBlur(
        column_strength.reshape(1, -1),
        (31, 1), 0
    ).flatten()

    centre_x = width // 2

    left_candidates = column_strength[
        search_left:centre_x
    ]

    right_candidates = column_strength[
        centre_x:search_right
    ]

    if left_candidates.size and right_candidates.size:
        left_x = search_left + int(
            np.argmax(left_candidates)
        )

        right_x = centre_x + int(
            np.argmax(right_candidates)
        )

        bottle_width = right_x - left_x

        if bottle_width >= width * 0.08:
            edge_region = edges[:, left_x:right_x]

            row_strength = np.sum(
                edge_region,
                axis=1,
                dtype=np.float32
            )

            row_strength = cv2.GaussianBlur(
                row_strength.reshape(-1, 1),
                (1, 21), 0
            ).flatten()

            top_search_end = int(height * 0.35)
            bottom_search_start = int(height * 0.65)

            detected_top = int(
                np.argmax(
                    row_strength[:top_search_end]
                )
            )

            detected_bottom = (
                bottom_search_start
                + int(np.argmax(
                    row_strength[bottom_search_start:]
                ))
            )

            if detected_bottom > detected_top:
                bx = left_x
                by = detected_top
                bw = bottle_width
                bh = detected_bottom - detected_top

                top_y = detected_top
                bottom_y = detected_bottom
                pixel_height = bottom_y - top_y

                cv2.rectangle(
                    bottle_mask,
                    (bx, by),
                    (bx + bw, by + bh),
                    255, -1
                )

                inner_left = int(bx + bw * 0.25)
                inner_right = int(bx + bw * 0.75)

                cv2.rectangle(
                    inspection,
                    (bx, by),
                    (bx + bw, by + bh),
                    (255, 0, 0), 2
                )

                cv2.rectangle(
                    inspection,
                    (inner_left, max(0, top_y - 20)),
                    (inner_right, min(height - 1, bottom_y)),
                    (255, 255, 0), 2
                )

                cv2.line(
                    inspection,
                    (inner_left, top_y),
                    (inner_right, top_y),
                    (255, 255, 0), 2
                )

                cv2.line(
                    inspection,
                    (inner_left, bottom_y),
                    (inner_right, bottom_y),
                    (255, 255, 0), 2
                )

                measurement_mask = np.zeros_like(edges)

                measurement_mask[
                    max(0, top_y - 20):min(height, bottom_y),
                    inner_left:inner_right
                ] = 255

                masked_edges = cv2.bitwise_and(
                    edges, measurement_mask
                )

                lines = cv2.HoughLinesP(
                    masked_edges,
                    rho=1,
                    theta=np.pi / 180,
                    threshold=12,
                    minLineLength=15,
                    maxLineGap=12
                )

                candidates = []

                if lines is not None:
                    for line in lines.reshape(-1, 4):
                        x1, y1, x2, y2 = map(int, line)

                        if abs(y2 - y1) > 4:
                            continue

                        length = abs(x2 - x1)

                        if length < 15:
                            continue

                        line_y = int((y1 + y2) / 2)

                        above = gray[
                            max(0, line_y - 10):
                            max(0, line_y - 3),
                            inner_left:inner_right
                        ]

                        below = gray[
                            min(height, line_y + 3):
                            min(height, line_y + 10),
                            inner_left:inner_right
                        ]

                        if above.size == 0 or below.size == 0:
                            continue

                        contrast = abs(
                            float(np.median(above))
                            - float(np.median(below))
                        )

                        score = length + contrast * 2

                        candidates.append(
                            (score, line_y, x1, x2)
                        )

                candidates.sort(reverse=True)

                for score, line_y, x1, x2 in candidates:
                    cv2.line(
                        inspection,
                        (x1, line_y),
                        (x2, line_y),
                        (0, 165, 255), 1
                    )

                reason = "No horizontal waterline found"

                if candidates:
                    best_score, waterline_y, _, _ = candidates[0]

                    distinct_candidates = [
                        candidate
                        for candidate in candidates[1:]
                        if abs(candidate[1] - waterline_y) > 8
                    ]

                    second_score = (
                        distinct_candidates[0][0]
                        if distinct_candidates else 0
                    )

                    cv2.line(
                        inspection,
                        (inner_left, waterline_y),
                        (inner_right, waterline_y),
                        (0, 255, 0), 2
                    )

                    if (
                        distinct_candidates
                        and best_score - second_score < 8
                    ):
                        reason = "Ambiguous horizontal lines"

                    else:
                        mm_per_pixel = (
                            FULL_HEIGHT_MM / pixel_height
                        )

                        liquid_height_mm = (
                            bottom_y - waterline_y
                        ) * mm_per_pixel

                        fill_percentage = (
                            liquid_height_mm
                            / TARGET_HEIGHT_MM
                        ) * 100

                        if (
                            MINIMUM_FILL
                            <= fill_percentage
                            <= MAXIMUM_FILL
                        ):
                            status = "PASS"
                            reason = "Within tolerance"

                        elif fill_percentage < MINIMUM_FILL:
                            status = "FAIL"
                            reason = "UNDERFILLED"

                        else:
                            status = "FAIL"
                            reason = "OVERFILLED"

            else:
                reason = "Bottle top and bottom not detected"

        else:
            reason = "Bottle boundaries too close"

    colour = (
        (0, 255, 0) if status == "PASS"
        else (0, 0, 255) if status == "FAIL"
        else (0, 165, 255)
    )

    panel_width = 300

    panel = np.full(
        (height, panel_width, 3),
        (35, 35, 35),
        dtype=np.uint8
    )

    cv2.putText(
        panel,
        "BOTTLE INSPECTION",
        (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62, (255, 255, 255), 2
    )

    cv2.line(
        panel,
        (12, 48),
        (panel_width - 12, 48),
        (100, 100, 100), 1
    )

    cv2.putText(
        panel,
        status,
        (12, 91),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66, colour, 2
    )

    words = reason.split()
    rows = []
    current = ""

    for word in words:
        test = (current + " " + word).strip()

        if len(test) > 27 and current:
            rows.append(current)
            current = word
        else:
            current = test

    if current:
        rows.append(current)

    for i, line in enumerate(rows[:3]):
        cv2.putText(
            panel,
            line,
            (12, 118 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49, (225, 225, 225), 1
        )

    if liquid_height_mm is not None:
        cv2.putText(
            panel,
            f"Height: {liquid_height_mm:.1f} mm",
            (12, 205),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (255, 255, 255), 2
        )

        cv2.putText(
            panel,
            f"Fill: {fill_percentage:.1f}%",
            (12, 241),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (255, 255, 255), 2
        )

    else:
        cv2.putText(
            panel,
            "Height: --",
            (12, 205),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (180, 180, 180), 1
        )

        cv2.putText(
            panel,
            "Fill: --",
            (12, 241),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (180, 180, 180), 1
        )

    cv2.line(
        panel,
        (12, 277),
        (panel_width - 12, 277),
        (100, 100, 100), 1
    )

    cv2.putText(
        panel,
        "Target: 175.0 mm",
        (12, 306),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50, (230, 230, 230), 1
    )

    cv2.putText(
        panel,
        "PASS: 171.5 - 178.5 mm",
        (12, 333),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46, (230, 230, 230), 1
    )

    cv2.putText(
        panel,
        "S: Save",
        (12, height - 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46, (180, 180, 180), 1
    )

    cv2.putText(
        panel,
        "Q: Quit",
        (12, height - 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46, (180, 180, 180), 1
    )

    display = np.hstack((inspection, panel))

    return display, bottle_mask, masked_edges, status, reason


def main():
    print("Starting Luxonis OAK live bottle inspection...")
    print("Press S to save the current inspection image")
    print("Press Q to quit")

    try:
        with dai.Pipeline() as pipeline:
            camera = pipeline.create(
                dai.node.Camera
            ).build()

            video_queue = camera.requestOutput(
                FRAME_SIZE,
                type=dai.ImgFrame.Type.BGR888i
            ).createOutputQueue()

            pipeline.start()

            last_inspection_time = time.monotonic()

            held_display = None
            held_mask = None
            held_edges = None

            while pipeline.isRunning():
                frame = video_queue.get()
                image = frame.getCvFrame()

                now = time.monotonic()
                elapsed = now - last_inspection_time

                remaining = max(
                    0.0,
                    INSPECTION_INTERVAL_SECONDS - elapsed
                )

                if elapsed >= INSPECTION_INTERVAL_SECONDS:
                    (
                        held_display,
                        held_mask,
                        held_edges,
                        status,
                        reason
                    ) = inspect_frame(image)

                    last_inspection_time = time.monotonic()

                    remaining = INSPECTION_INTERVAL_SECONDS

                    print(
                        "Inspection:",
                        status,
                        "-",
                        reason
                    )

                if held_display is None:
                    panel = np.full(
                        (image.shape[0], 300, 3),
                        35,
                        dtype=np.uint8
                    )

                    cv2.putText(
                        panel,
                        "BOTTLE INSPECTION",
                        (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (255, 255, 255), 2
                    )

                    cv2.putText(
                        panel,
                        "WAITING FOR RESULT",
                        (12, 91),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.53, (0, 165, 255), 2
                    )

                    detection_view = image.copy()

                else:
                    panel = held_display[
                        :, image.shape[1]:
                    ].copy()

                    detection_view = held_display[
                        :, :image.shape[1]
                    ].copy()

                cv2.rectangle(
                    panel,
                    (8, 350),
                    (292, 408),
                    (35, 35, 35),
                    -1
                )

                cv2.putText(
                    panel,
                    f"Next inspection: {remaining:.1f}s",
                    (12, 378),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1
                )

                cv2.putText(
                    panel,
                    "Updates every 5 seconds",
                    (12, 402),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (185, 185, 185), 1
                )

                display = np.hstack(
                    (image, panel, detection_view)
                )

                cv2.imshow(
                    "Live Bottle Inspection",
                    display
                )

                if SHOW_DEBUG and held_mask is not None:
                    cv2.imshow(
                        "Bottle Detection Mask",
                        held_mask
                    )

                    cv2.imshow(
                        "Masked Canny Edges",
                        held_edges
                    )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("s"):
                    filename = IMAGE_FOLDER / (
                        "inspection_"
                        + datetime.now().strftime(
                            "%Y%m%d_%H%M%S"
                        )
                        + ".jpg"
                    )

                    if cv2.imwrite(str(filename), display):
                        print("Saved:", filename)
                    else:
                        print("Could not save inspection image")

                elif key in (ord("q"), 27):
                    break

    except KeyboardInterrupt:
        print("Interrupted by user")

    finally:
        cv2.destroyAllWindows()
        print("Camera stopped.")


if __name__ == "__main__":
    main()
