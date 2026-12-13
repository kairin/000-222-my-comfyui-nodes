"""Use a ComfyUI OpenPose detection as an editable still-image sequence."""

from copy import deepcopy
import math

import nodes


PARTS = {
    "body": ("pose_keypoints_2d", 20),
    "rhand": ("hand_right_keypoints_2d", 21),
    "lhand": ("hand_left_keypoints_2d", 21),
    "face": ("face_keypoints_2d", 70),
}


def triples(values):
    if not values:
        return []
    if isinstance(values[0], (list, tuple)):
        return [list(point) for point in values]
    return [list(point) for point in zip(values[::3], values[1::3], values[2::3])]


def normalized_people(people, width, height):
    for person in people:
        points = {
            name: triples(person.get(field))
            for name, (field, _) in PARTS.items()
        }
        visible = [p for part in points.values() for p in part if p[2] > 0]
        pixels = any(abs(x) > 2 or abs(y) > 2 for x, y, _ in visible)
        yield {
            name: [
                [x / width if pixels else x, y / height if pixels else y, confidence]
                if confidence > 0 and all(map(math.isfinite, (x, y, confidence)))
                else [0.0, 0.0, 0.0]
                for x, y, confidence in part
            ]
            for name, part in points.items()
        }


def body_area(person):
    visible = [(x, y) for x, y, confidence in person["body"] if confidence > 0]
    if len(visible) < 3:
        return -1
    xs, ys = zip(*visible)
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


class MagosPhotoTimeline:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pose_keypoints": ("POSE_KEYPOINT",),
            "photo": ("IMAGE",),
            "timeline_frames": ("INT", {"default": 12, "min": 2, "max": 120}),
        }}

    RETURN_TYPES = ("KEYFRAME_DATA", "IMAGE")
    RETURN_NAMES = ("keyframe_data", "editor_backgrounds")
    FUNCTION = "prepare"
    CATEGORY = "image/pose"

    def prepare(self, pose_keypoints, photo, timeline_frames):
        if len(pose_keypoints) != 1 or photo.shape[0] != 1:
            raise ValueError("Connect a single input photo and its pose keypoints.")
        pose = pose_keypoints[0]
        input_width, input_height = pose["canvas_width"], pose["canvas_height"]
        people = list(normalized_people(pose["people"], input_width, input_height))
        if not people or max(map(body_area, people)) < 0:
            raise ValueError("The photo has no usable body pose.")
        index = max(range(len(people)), key=lambda i: body_area(people[i]))
        subject = people.pop(index)
        # Keep the editing canvas small even with a full-resolution source photo.
        scale = min(1.0, 768 / max(input_width, input_height))
        width, height = max(1, round(input_width * scale)), max(1, round(input_height * scale))
        frame = {"width": width, "height": height}
        for name, (_, count) in PARTS.items():
            points = [[x * width, y * height, confidence] for x, y, confidence in subject[name][:count]]
            if points or name == "body":
                points.extend([[0.0, 0.0, 0.0] for _ in range(count - len(points))])
                frame[name] = points
            else:
                frame[name] = None
        # expand() provides a background at each frame without copying the photo.
        keyframes = {
            "frames": {i: deepcopy(frame) for i in range(timeline_frames)},
            "frame_count": timeline_frames,
            "width": width,
            "height": height,
            "overrides": {},
            "z_depth": {},
            "smooth_window": 0,
            "other_people": people,
        }
        return keyframes, photo.expand(timeline_frames, -1, -1, -1)


class MagosOpenPoseSequence:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pose_keypoints": ("POSE_KEYPOINT",),
            "keyframe_data": ("KEYFRAME_DATA",),
            "render_face": ("BOOLEAN", {"default": True}),
            "keyframes_only": ("BOOLEAN", {"default": False}),
            # Off by default for old workflows.  The saved photo workflows opt
            # into this deliberately, so reopening an unrelated graph cannot
            # change its output.
            "auto_motion": ("BOOLEAN", {"default": False}),
            "motion_mode": (["off", "gentle_wave"], {"default": "off"}),
            "motion_amplitude": ("FLOAT", {"default": 0.035, "min": 0.0,
                                  "max": 0.2, "step": 0.005}),
            "motion_phase": ("FLOAT", {"default": 0.0, "min": 0.0,
                              "max": 1.0, "step": 0.01}),
            "frames_per_second": ("INT", {"default": 12, "min": 1,
                                   "max": 120}),
        }}

    RETURN_TYPES = ("IMAGE", "POSE_KEYPOINT")
    RETURN_NAMES = ("ordered_guides", "ordered_keypoints")
    OUTPUT_IS_LIST = (True, False)
    FUNCTION = "render"
    CATEGORY = "image/pose"

    def render(self, pose_keypoints, keyframe_data, render_face, keyframes_only,
               auto_motion=False, motion_mode="off", motion_amplitude=0.035,
               motion_phase=0.0, frames_per_second=12):
        if not pose_keypoints:
            raise ValueError("Magos did not produce any pose frames.")
        frames = sorted({0, *(int(key) for key in keyframe_data["overrides"]
                               if 0 <= int(key) < len(pose_keypoints))})
        # Automatic motion is an all-frames render.  Manual edits are already
        # baked by DWPoseTERenderer and remain the base skeleton for every
        # corresponding frame.  `keyframes_only` is retained only for legacy
        # workflows where automatic motion is off.
        use_motion = auto_motion and motion_mode != "off" and motion_amplitude > 0
        indices = (range(len(pose_keypoints)) if use_motion else
                   (frames if keyframes_only else range(frames[-1] + 1)))
        draw = nodes.NODE_CLASS_MAPPINGS["RenderPeopleKps"]()
        images, keypoints = [], []
        for index in indices:
            frame = pose_keypoints[index]
            width, height = frame["canvas_width"], frame["canvas_height"]
            people = list(normalized_people(frame["people"], width, height))
            if use_motion:
                people = apply_gentle_wave(
                    people, index, len(pose_keypoints), motion_amplitude,
                    motion_phase)
            people += keyframe_data.get("other_people", [])
            export = {
                **frame,
                "people": [
                    {field: [value for point in person[name] for value in point] or None
                     for name, (field, _) in PARTS.items()}
                    for person in people
                ],
            }
            images.append(draw.render([export], True, True, render_face)[0])
            keypoints.append(export)
        return images, keypoints


def apply_gentle_wave(people, index, frame_count, amplitude, phase):
    """Return a deterministic, source-skeleton-relative mild pose variation.

    This changes visible body/hand joint coordinates, not an image transform.
    Face points stay fixed to protect source identity and facial references.
    Coordinates are normalized OpenPose values.  The displacement is zero at
    the first frame, which keeps the source pose as the clip's first guide.
    """
    if frame_count < 2:
        return people
    progress = index / (frame_count - 1)
    wave = math.sin(2 * math.pi * (progress + phase)) - math.sin(2 * math.pi * phase)
    moved = deepcopy(people)
    for person in moved:
        body = person.get("body") or []
        # Anchor hips / torso; wave shoulders, elbows, wrists, and hands with
        # a smoothly decreasing amount toward the shoulder.
        for joint, factor in ((2, .35), (3, .72), (4, 1.0),
                              (5, -.35), (6, -.72), (7, -1.0)):
            if joint < len(body) and body[joint][2] > 0:
                body[joint][1] = min(1.0, max(0.0, body[joint][1] - wave * amplitude * factor))
                body[joint][0] = min(1.0, max(0.0, body[joint][0] + wave * amplitude * .18 * factor))
        for hand_name, sign in (("rhand", 1), ("lhand", -1)):
            for point in person.get(hand_name) or []:
                if point[2] > 0:
                    point[1] = min(1.0, max(0.0, point[1] - wave * amplitude * sign))
                    point[0] = min(1.0, max(0.0, point[0] + wave * amplitude * .12 * sign))
    return moved


NODE_CLASS_MAPPINGS = {
    "MagosPhotoTimeline": MagosPhotoTimeline,
    "MagosOpenPoseSequence": MagosOpenPoseSequence,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MagosPhotoTimeline": "Photo to Magos Timeline",
    "MagosOpenPoseSequence": "Render OpenPose Frames in Order",
}
