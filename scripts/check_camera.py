"""Opens the webcam and shows the picture. Press q to quit."""
import cv2

from common import load_config, open_camera

cap = open_camera(load_config())
print("Camera OK:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("camera check (q to quit)", cv2.flip(frame, 1))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
