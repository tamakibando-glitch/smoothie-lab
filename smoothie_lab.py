import cv2
import numpy as np
import time
import os
import sys
from ffpyplayer.player import MediaPlayer
VIDEO_FILE = 'instruction.mp4'
FADE_SECONDS = 2
SCREEN_W, SCREEN_H = (480, 720)

def resource_path(name):
    if getattr(sys, 'frozen', False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, name)

def choose_camera():
    print('Which camera do you want to use?')
    print('  1 = Laptop webcam')
    print('  2 = USB camera')
    choice = input('Type 1 or 2 and press Enter: ').strip()
    index = 1 if choice == '2' else 0
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        print('Could not open that camera. Check it is connected and try again.')
        sys.exit()
    return camera

def main():
    video_path = resource_path(VIDEO_FILE)
    if not os.path.exists(video_path):
        print('Video not found:', video_path)
        sys.exit()
    camera = choose_camera()
    face_finder = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    state = 'idle'
    player = None
    last_frame = None
    start_time = 0
    frames_without_person = 0
    print('Running. Press Q in the window to quit.')
    while True:
        ok, cam_frame = camera.read()
        if not ok:
            print('Camera problem.')
            break
        gray = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2GRAY)
        faces = face_finder.detectMultiScale(gray, 1.3, 5, minSize=(80, 80))
        person_here = len(faces) > 0
        screen = np.zeros((SCREEN_H, SCREEN_W, 3), dtype=np.uint8)
        if state == 'idle':
            if person_here:
                player = MediaPlayer(video_path)
                player.set_volume(0)
                start_time = time.time()
                state = 'fade_in'
        elif state in ('fade_in', 'playing'):
            frame, status = player.get_frame()
            if status == 'eof':
                player.close_player()
                state = 'fade_out'
                start_time = time.time()
            else:
                if frame is not None:
                    image, _ = frame
                    w, h = image.get_size()
                    pixels = np.frombuffer(image.to_bytearray()[0], dtype=np.uint8)
                    pixels = pixels.reshape(h, w, 3)
                    pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
                    last_frame = cv2.resize(pixels, (SCREEN_W, SCREEN_H))
                alpha = 1.0
                if state == 'fade_in':
                    alpha = (time.time() - start_time) / FADE_SECONDS
                    if alpha >= 1:
                        alpha = 1.0
                        state = 'playing'
                player.set_volume(alpha)
                if last_frame is not None:
                    screen = cv2.convertScaleAbs(last_frame, alpha=alpha)
        elif state == 'fade_out':
            alpha = 1 - (time.time() - start_time) / FADE_SECONDS
            if alpha <= 0:
                state = 'wait'
                frames_without_person = 0
            else:
                screen = cv2.convertScaleAbs(last_frame, alpha=alpha)
        elif state == 'wait':
            if person_here:
                frames_without_person = 0
            else:
                frames_without_person += 1
                if frames_without_person > 30:
                    state = 'idle'
        cv2.imshow('Smoothie Lab', screen)
        if cv2.waitKey(10) & 255 == ord('q'):
            break
    if player is not None:
        player.close_player()
    camera.release()
    cv2.destroyAllWindows()
main()
