# Hand gesture control

![python](https://img.shields.io/badge/python-12334b?style=flat-square) ![mediapipe](https://img.shields.io/badge/mediapipe-12334b?style=flat-square)

Python coursework mapping MediaPipe hand landmarks to desktop controls.

[Browse source and files](https://github.com/Muhammad-Yousif-Shar-Balouch/DSA-Project)

## Repository view

![GitHub repository page, captured before this guide was added](repository-view.png)

This is the public repository page, not a running application.

## Structure

```mermaid
flowchart LR
  n0["Camera"] --> n1["hand landmarks"]
  n1["hand landmarks"] --> n2["distances"]
  n2["distances"] --> n3["desktop actions"]
```

## Set up and use

Inspect new2.py before running. On Windows, use a virtual environment with compatible versions of opencv-python, mediapipe, screen-brightness-control, numpy, pycaw, comtypes and scipy. This snapshot has no pinned dependency file. Confirm a compatible MediaPipe Hands API.

## Verification checklist

Run `python -m py_compile new2.py`. Review system actions before launching `python new2.py`. Use a test session with camera consent and verify that controls stop when the camera closes.

These are proposed checks. No execution results are claimed.

## Learning goals and safeguards

Explain landmark distances and noise. Document device changes, supported Python versions and a reliable stop control. Keep recordings private.

## Contributions and rights

Discuss scope with the project owner before contributing. Use a topic branch, document test results and avoid uploading coursework, real user data or third-party material without permission. Confirm team and university rights before choosing a license.
