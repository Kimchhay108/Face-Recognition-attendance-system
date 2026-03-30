import cv2
import face_recognition
import os
import numpy as np
import pandas as pd
from datetime import datetime, time

path = 'dataset'
images = []
classNames = []
FACE_MATCH_THRESHOLD = 0.54
SINGLE_PERSON_THRESHOLD = 0.48
MIN_SECOND_BEST_GAP = 0.05
FRAME_RESIZE_SCALE = 0.5
CLASS_START_TIME = time(8, 0, 0)
CLASS_END_TIME = time(11, 0, 0)


def normalize_person_name(filename_stem):
    # Allow filenames like john_1.jpg, john-2.jpg, john 3.jpg to map to JOHN.
    base = filename_stem.replace('-', '_').replace(' ', '_')
    return base.split('_')[0]


def read_attendance_csv():
    try:
        df = pd.read_csv('attendance.csv')
    except Exception:
        df = pd.DataFrame(columns=["Name", "Date", "Time", "Status"])

    # Upgrade legacy file format if needed.
    if 'Date' not in df.columns:
        df['Date'] = datetime.now().strftime('%Y-%m-%d')
    if 'Status' not in df.columns:
        df['Status'] = ''
    if 'Time' not in df.columns:
        df['Time'] = ''

    return df[["Name", "Date", "Time", "Status"]]


def status_for_arrival(arrival_time):
    if arrival_time < CLASS_START_TIME:
        return "Present"
    if arrival_time <= CLASS_END_TIME:
        return "Late"
    return "Absent"


def is_confident_match(face_distances, best_index):
    best_distance = float(face_distances[best_index])

    # If only one known person exists, use a stricter threshold to avoid look-alike false positives.
    if len(face_distances) == 1:
        return best_distance <= SINGLE_PERSON_THRESHOLD

    sorted_distances = np.sort(face_distances)
    second_best_distance = float(sorted_distances[1])
    return (
        best_distance <= FACE_MATCH_THRESHOLD
        and (second_best_distance - best_distance) >= MIN_SECOND_BEST_GAP
    )


# Load images
for file in sorted(os.listdir(path)):
    img = cv2.imread(f'{path}/{file}')
    if img is not None:
        images.append(img)
        stem = os.path.splitext(file)[0]
        classNames.append(normalize_person_name(stem))


# Encode faces
def findEncodings(img_list, names):
    encodeList = []
    validNames = []
    for img, name in zip(img_list, names):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if len(encodes) == 0:
            continue
        encodeList.append(encodes[0])
        validNames.append(name)
    return encodeList, validNames


encodeListKnown, classNames = findEncodings(images, classNames)
rosterNames = sorted(set([n.upper() for n in classNames]))

if len(encodeListKnown) == 0:
    print("No valid face encodings found in dataset.")
    raise SystemExit(1)


def markAttendance(name):
    now = datetime.now()
    today = now.strftime('%Y-%m-%d')
    timeString = now.strftime('%H:%M:%S')

    df = read_attendance_csv()
    already_marked_today = ((df['Name'].astype(str).str.upper() == name.upper()) & (df['Date'] == today)).any()

    if not already_marked_today:
        status = status_for_arrival(now.time())
        df.loc[len(df)] = [name.upper(), today, timeString, status]
        df.to_csv('attendance.csv', index=False)


def mark_absent_no_shows(roster_names):
    today = datetime.now().strftime('%Y-%m-%d')
    df = read_attendance_csv()

    today_names = set(df.loc[df['Date'] == today, 'Name'].astype(str).str.upper().values)

    for person in roster_names:
        if person not in today_names:
            df.loc[len(df)] = [person, today, '--:--:--', 'Absent']

    df.to_csv('attendance.csv', index=False)


# Start camera (Windows-friendly fallback sequence)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Could not open webcam. Check camera permissions or device index.")
    raise SystemExit(1)

# Use a larger capture size to keep more face detail.
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    success, img = cap.read()
    if not success:
        break

    imgSmall = cv2.resize(img, (0, 0), None, FRAME_RESIZE_SCALE, FRAME_RESIZE_SCALE)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgSmall, model="hog")
    encodesCurFrame = face_recognition.face_encodings(imgSmall, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        name = "UNKNOWN"
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

        if len(faceDis) > 0:
            matchIndex = np.argmin(faceDis)
            if is_confident_match(faceDis, matchIndex):
                name = classNames[matchIndex].upper()
                markAttendance(name)

        y1, x2, y2, x1 = faceLoc
        scale_back = int(1 / FRAME_RESIZE_SCALE)
        y1, x2, y2, x1 = y1 * scale_back, x2 * scale_back, y2 * scale_back, x1 * scale_back

        boxColor = (0, 255, 0) if name != "UNKNOWN" else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), boxColor, 2)
        cv2.putText(img, name, (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow('Attendance System', img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

mark_absent_no_shows(rosterNames)

cap.release()
cv2.destroyAllWindows()