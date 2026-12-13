"""Select one person from OpenPose-format keypoints without changing the canvas."""
import math


class SinglePosePerson:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pose_keypoints": ("POSE_KEYPOINT",),
                "person": ("INT", {
                    "default": 0, "min": 0, "max": 100,
                    "tooltip": "0 selects the largest visible body. 1 and above select a detection in DWPose order.",
                }),
            },
        }

    RETURN_TYPES = ("POSE_KEYPOINT",)
    RETURN_NAMES = ("single_pose",)
    FUNCTION = "select"
    CATEGORY = "image/pose"

    @staticmethod
    def body_size(person):
        points = person.get("pose_keypoints_2d") or []
        if points and isinstance(points[0], (list, tuple)):
            triples = points
        else:
            triples = zip(points[::3], points[1::3], points[2::3])
        visible = [
            (x, y) for x, y, confidence in triples
            if confidence > 0.1 and math.isfinite(x) and math.isfinite(y)
        ]
        if len(visible) < 3:
            return None
        xs, ys = zip(*visible)
        return (max(xs) - min(xs)) * (max(ys) - min(ys)), len(visible)

    def select(self, pose_keypoints, person):
        if not isinstance(pose_keypoints, list) or len(pose_keypoints) != 1:
            raise ValueError("Connect DWPose keypoints for one photo.")
        frame = pose_keypoints[0]
        people = frame.get("people", [])
        if not people:
            raise ValueError("DWPose found no people. Choose an image with a visible body.")
        if person:
            if person > len(people):
                raise ValueError(f"DWPose detected {len(people)} people. Choose 0 through {len(people)}.")
            selected = people[person - 1]
            if self.body_size(selected) is None:
                raise ValueError("That detection has too few body keypoints. Select another person.")
        else:
            candidates = [(score, idx) for idx, candidate in enumerate(people)
                          if (score := self.body_size(candidate)) is not None]
            if not candidates:
                raise ValueError("DWPose found no usable body skeleton. Choose a clearer pose photo.")
            _, idx = max(candidates, key=lambda entry: (entry[0], -entry[1]))
            selected = people[idx]
        return ([{**frame, "people": [selected]}],)


NODE_CLASS_MAPPINGS = {"SinglePosePerson": SinglePosePerson}
NODE_DISPLAY_NAME_MAPPINGS = {"SinglePosePerson": "Select One Pose Person"}
