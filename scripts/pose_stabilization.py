"""Optional, causal stabilization for Fast SAM 3D Body's MHR body-only output.

Use one PoseStabilizer per video stream. Pass all visible people from a frame
together in camera coordinates (meters), with stable track IDs and source time
in seconds. Only the predicted geometry is used. No labels or future frames.
"""
import numpy as np


# MHR-70 keypoint indices. Right arm, left arm, right leg, left leg.
BASE = [6, 5, 10, 9]
TIP = [41, 62, 14, 13]
PAIRS = [8, 41, 7, 62, 12, 14, 11, 13]

# Corresponding chain and extremity angles in the 204-value MHR pose/scale vector.
LIMBS = (
    (slice(30, 40), slice(68, 95)),
    (slice(40, 50), slice(95, 122)),
    (slice(50, 59), slice(126, 130)),
    (slice(59, 68), slice(122, 126)),
)


def depth_gaps(joints, vertices, translation):
    """Estimate how far each joint lies behind the nearest predicted surface."""
    # Subsample the meshes of everyone in the same image. Normalized image
    # coordinates cancel the shared focal length and image center.
    sample = (vertices[:, ::6] + translation[:, None, :]).reshape(-1, 3)
    sample = sample[sample[:, 2] > 0.05]
    x = sample[:, 0] / sample[:, 2]
    y = sample[:, 1] / sample[:, 2]
    targets = (joints[:, PAIRS] + translation[:, None, :]).reshape(-1, 3)
    gaps = np.zeros(len(targets), np.float32)
    for i, (a, b, z) in enumerate(targets):
        if z > 0.05:
            near_ray = (x - a / z) ** 2 + (y - b / z) ** 2 < (0.039 / z) ** 2
            gaps[i] = z - np.min(sample[:, 2], where=near_ray, initial=z)
    return gaps.reshape(len(joints), 8)


class Motion:
    """State for a single track. Filter local angles before reconstructing the mesh."""

    def __init__(self):
        self.time = None

    def step(self, time, joints, params, shape, gaps):
        tip = joints[TIP] - joints[BASE]
        # Allow for tissue between the joint center and the skin. A hidden
        # elbow alone matters less than a hidden wrist.
        hidden = np.clip((gaps.reshape(4, 2) - 0.085) / 0.09, 0., 1.)
        hidden = np.maximum(0.3 * hidden[:, 0], hidden[:, 1])
        dt = time - self.time if self.time is not None else 0.
        self.time = time
        if not 0. < dt <= 0.20:
            self.tip = tip
            self.velocity = np.zeros_like(tip)
            self.hidden = hidden
            self.pose = params.copy()
            self.drift = np.zeros_like(params)
            self.shape = shape.copy()
            return self.pose, self.shape

        dt = max(dt, 1. / 120)
        velocity = (tip - self.tip) / dt
        self.tip = tip
        # Trust rapid movement when two successive displacements agree.
        speed = np.linalg.norm(velocity, axis=1)
        prior = np.linalg.norm(self.velocity, axis=1)
        dot = (velocity * self.velocity).sum(axis=1)
        coherent = np.clip(dot / np.maximum(0.001, np.maximum(speed, prior)) / 1.45, 0., 1.)
        self.velocity = velocity
        self.hidden = np.maximum(hidden, self.hidden * np.float32(np.exp(-dt / 0.07)))

        # Gains are specified at 30 Hz and converted using the source timestamp.
        gain = np.full_like(params, 0.47)
        gain[:3] = 1.
        gain[130:] = 0.24
        visible = 0.47 + 0.41 * coherent
        obscured = 0.21 + 0.25 * coherent
        limb_gain = visible + self.hidden * (obscured - visible)
        # Dampen an isolated snap, but let a sustained pose take over.
        snap = np.minimum(1., 2.5 / np.maximum(0.001, speed))
        limb_gain *= 1. - self.hidden * (1. - coherent) * (1. - snap)
        for value, (chain, extremity) in zip(limb_gain, LIMBS):
            gain[chain] = gain[extremity] = value
        alpha = 1. - (1. - gain) ** (30. * dt)

        delta = params - self.pose
        # Only rotation angles wrap at +/-pi. Avoid interpolating across
        # different Euler representations of the root.
        delta[3:130] = (delta[3:130] + np.pi) % (2 * np.pi) - np.pi
        if np.max(np.abs(delta[3:6])) > 1.5:
            self.pose = self.pose.copy()
            self.pose[3:6] = params[3:6]
            delta[3:6] = 0.
        advance = np.where(delta * self.drift > 0., self.drift * dt, 0.)
        advance = np.clip(advance, -np.abs(delta), np.abs(delta))
        update = alpha * delta + 0.45 * (1. - alpha) * advance
        # Limit the angular step most strongly for hidden limbs.
        for obscurity, (chain, distal) in zip(self.hidden, LIMBS):
            limit = (6. + 4. * (1. - obscurity)) * dt
            turn = np.linalg.norm(update[chain])
            if turn > limit:
                update[chain] *= limit / turn
                update[distal] *= limit / turn
        retain = 0.55 ** (30. * dt)
        self.drift = retain * self.drift + (1. - retain) * update / dt
        self.drift[:3] = self.drift[130:] = 0.
        self.pose = self.pose + update
        self.shape = self.shape + (1. - 0.76 ** (30. * dt)) * (shape - self.shape)
        return self.pose, self.shape


class PoseStabilizer:
    """Keep history by track ID, independent of the order of people in a batch."""

    def __init__(self):
        self.tracks = {}

    def reset(self):
        self.tracks.clear()

    def update(self, time, track_ids, joints, vertices, translation, params, shape):
        """Return new (N, 204) pose and (N, 45) shape arrays for one video frame.

        Call reset() for a cut or empty frame. Absent tracks are dropped. Callers
        that reuse numeric IDs must also reset when an ID is reassigned.
        """
        n = len(track_ids)
        if len(set(track_ids)) != n or not np.isfinite(time):
            raise ValueError("Expected distinct track IDs and a finite timestamp")
        if params.shape != (n, 204) or shape.shape != (n, 45) or translation.shape != (n, 3):
            raise ValueError("Expected one MHR pose, shape and camera translation per track")
        if joints.shape != (n, 70, 3) or vertices.ndim != 3 or vertices.shape[0] != n or vertices.shape[-1] != 3:
            raise ValueError("Expected MHR-70 joints and 3D vertices for each track")
        gaps = depth_gaps(joints, vertices, translation)
        filtered, shapes = np.empty_like(params), np.empty_like(shape)
        tracks = {}
        for i, key in enumerate(track_ids):
            state = self.tracks.get(key) or Motion()
            filtered[i], shapes[i] = state.step(time, joints[i], params[i], shape[i], gaps[i])
            tracks[key] = state
        self.tracks = tracks
        return filtered, shapes


class BodyRig:
    """Rebuild MHR-70 joints and surface together without rerunning the encoder."""

    def __init__(self, head, count, *, use_graph=False):
        import torch

        self.head = head
        device = head.keypoint_mapping.device
        self.params = torch.zeros((count, 204), device=device)
        self.shape = torch.zeros((count, 45), device=device)
        self.expression = torch.zeros((count, 72), device=device)
        self.use_graph = use_graph
        self.graph = None

    def _geometry(self):
        import torch

        vertices, skeleton = self.head.mhr(self.shape, self.params, self.expression, False)
        # Match the body-only head with zero expression and correctives disabled.
        # Convert centimeters to meters and change to the camera's axes.
        vertices = vertices * 0.01
        points = torch.cat((vertices, skeleton[:, :, :3] * 0.01), 1)
        joints = torch.matmul(self.head.keypoint_mapping[:70], points)
        vertices[..., 1:].neg_()
        joints[..., 1:].neg_()
        return joints, vertices

    def rebuild(self, params, shape):
        """Return camera-oriented joints and vertices in meters, before translation."""
        import torch

        if params.shape != self.params.shape or shape.shape != self.shape.shape:
            raise ValueError("Rig batch size must match the number of people")
        with torch.no_grad():
            self.params.copy_(torch.from_numpy(params))
            self.shape.copy_(torch.from_numpy(shape))
            if self.use_graph:
                if self.graph is None:
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self._geometry()
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=stream):
                        self.output = self._geometry()
                self.graph.replay()
                output = self.output
            else:
                output = self._geometry()
            return tuple(x.cpu().numpy() for x in output)
