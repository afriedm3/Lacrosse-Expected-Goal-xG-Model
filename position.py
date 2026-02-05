#Code that converts from video pixel coordinates to location on the field in feet. The origin will be set to the center of the goal line.
# in terminal run: conda activate lax-model (this is your environment/kernel)



import cv2
import tkinter as tk
from tkinter import filedialog
import numpy as np
import pandas as pd
import os


# ----------------------------
# Data containers
# ----------------------------
points = {
    "shooter": [],
    "middle_goal": [],
    "25_hash_far": [],
    "25_hash_near": [],
    "goal_near": [],
    "15_hash_near": [],
    "30_and_near_hash": [],
    "nearest_defender":[]
}

labels = ["shooter", "middle_goal", "25_hash_far", "25_hash_near", "goal_near", "15_hash_near", "30_and_near_hash", "nearest_defender"]

clicked_point = None

# ----------------------------
# Mouse callback
# ----------------------------
def click_event(event, x, y, flags, param):
    global clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)

# ----------------------------
# File picker
# ----------------------------
root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Select image",
    initialdir="./Shot Film Data",
    filetypes=(("Image files", "*.jpg *.png"),)
)

if not file_path:
    raise SystemExit("No file selected")

frame = cv2.imread(file_path)

# ----------------------------
# Annotation loop
# ----------------------------
cv2.namedWindow("Image_Window")

for label in labels:
    clicked_point = None

    img = frame.copy()
    cv2.putText(
        img,
        f"Click {label}, then press any key",
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow("Image_Window", img)
    cv2.setMouseCallback("Image_Window", click_event, label)

    cv2.waitKey(0)  # wait for key press

    if clicked_point is not None:
        points[label].append(clicked_point)
    else:
        print(f"No click registered for {label}")

cv2.destroyAllWindows()

# ----------------------------
# Result
# ----------------------------
print("\nCollected points:")
for k, v in points.items():
    print(f"{k}: {v}")


field_points = {
    "goal": (0.0, 0.0),
    "goal_near": (1.0, 0.0),
    "hash_far": (-6.67, 15.0),
    "hash_near": (6.67, 15.0),
    "30_and_near_hash": (6.67, 20)
}

img_pts = np.array([
    points["middle_goal"][0],
    points["goal_near"][0],
    points["25_hash_far"][0],
    points["25_hash_near"][0],
    points["30_and_near_hash"][0]
], dtype=np.float32)

field_pts = np.array([
    field_points["goal"],
    field_points["goal_near"],
    field_points["hash_far"],
    field_points["hash_near"],
    field_points["30_and_near_hash"]
], dtype=np.float32)

H, status = cv2.findHomography(img_pts, field_pts)

def pixel_to_field(pt, H):
    p = np.array([[pt[0], pt[1], 1.0]], dtype=np.float32).T
    q = H @ p
    x = float(q[0] / q[2])
    y = float(q[1] / q[2])
    return x, y

shooter_px = points["shooter"][0]
x_yd, y_yd = pixel_to_field(shooter_px, H)

defender_px = points["nearest_defender"][0]
d_x_yd, d_y_yd = pixel_to_field(defender_px, H)

test_px = points["15_hash_near"] [0]
test_x_yd, test_y_yd = pixel_to_field(test_px, H)

error = ((6.67 - test_x_yd)**2 + (5 - test_y_yd)**2)**0.5
print(f"Shooter field location (yd): ({x_yd:.2f}, {y_yd:.2f})")
print(f"Error at 15 yd near hash is:" + str(error))
print(f"Nearest defender field location (yd): ({d_x_yd:.2f}, {d_y_yd:.2f})")

distance_to_goal = (x_yd**2 + y_yd**2)**0.5
distance_to_defender = ((x_yd-d_x_yd)**2 + (y_yd-d_y_yd)**2)**0.5

x = input("would you like to input values into data? (y/n)")

if x == "y":


    frame_id = os.path.splitext(os.path.basename(file_path))[0]  
    print(frame_id)

    df = pd.read_csv("/Users/asherfriedman/Documents/Lacrosse Model Full/xG_data_edit.csv")

    output = []
    for i in [-x_yd, y_yd, error, -d_x_yd, d_y_yd, distance_to_goal, distance_to_defender]:
        x = round(i, 2)
        output.append(x)

    print(output)

    
    df.loc[df["frame_id"] == frame_id, [
        "X_yd_coordinate", 
        "Y_yd_coordinate", 
        "error at near 15 yd hash", 
        "nearest_defender_x_yd", 
        "nearest_defender_y_yd",
        "distance_to_goal",
        "distance_nearest_defender"
        ]] = output
    


    df.to_csv("/Users/asherfriedman/Documents/Lacrosse Model Full/xG_data_edit.csv", index = False)


