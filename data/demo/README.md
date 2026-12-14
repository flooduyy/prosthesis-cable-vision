# Demo dataset

The dataset contains 18 stereo pairs captured with a ZED 2i in HD mode. The subject is a body-powered prosthesis test rig photographed front-on against a white background. Each frame is 1280 × 720 pixels.

| Moments | Rig configuration |
|---|---|
| 1–3 | Straight arm, perpendicular to the body |
| 4–6 | Shoulder bent 45° |
| 7–9 | Shoulder and elbow bent 45° |
| 10–12 | Elbow bent 45° |
| 13–15 | Elbow and wrist bent 45° |
| 16–18 | Wrist bent 45° |

Within each group, the gripper is open in the first pair, neutral in the second, and closed in the third. The expected direction of cable-length change was set by that capture protocol. The trial recorded no independent physical length measurements.

Pairs are stored as `images/momentN_left.jpg` and `images/momentN_right.jpg`. [The demo calibration](zed2i-hd.conf) contains the HD focal lengths, principal point and stereo baseline used by the simplified projection model. The images and calibration accompany the code to reproduce the experiment.
