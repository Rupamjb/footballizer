# AGENTS.md - Coding Guidelines for Football Analysis Project

This file provides guidelines and instructions for agents working on this codebase.

## Project Overview

This is a football video analysis system that uses YOLO models for object detection, tracking, keypoints detection, club assignment, speed estimation, and ball possession tracking. The project is structured as a modular Python package with components for tracking, annotation, club assignment, position mapping, and file writing.

## Tech Stack

- **Python**: 3.6+
- **Core Libraries**: opencv-python, ultralytics, supervision, torch, scikit_learn, pandas, scipy
- **Models**: YOLO11s (object detection), YOLO11n-pose (keypoints detection)

---

## Build/Lint/Test Commands

### Running the Main Script

```bash
python main.py
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Running Single Tests

This project does **not** have a formal test suite. To test functionality:

1. **Run on a single video**: Edit `main.py` to set input/output paths
   ```bash
   python main.py
   ```

2. **Test specific module**: Import and test in Python
   ```python
   from tracking import ObjectTracker
   from position_mappers import ObjectPositionMapper
   # Test individual components
   ```

3. **Run Jupyter notebooks**: Open notebooks in `models/train/` for model training
   ```bash
   jupyter notebook models/train/object_detection/object_detection_train.ipynb
   ```

### Type Checking

No formal type checker is configured. If adding one, consider:
```bash
# Optional: Install mypy
pip install mypy
mypy .  # Run type checking
```

### Linting

No formal linter is configured. If adding one, consider:
```bash
# Optional: Install ruff
pip install ruff
ruff check .  # Run linting
```

---

## Code Style Guidelines

### General Principles

- **Write clean, readable code** - Follow the existing patterns in the codebase
- **Keep functions focused** - Each function should do one thing well
- **Add type hints** - Use type annotations for function parameters and return values
- **Document public APIs** - Use Google-style docstrings for classes and functions

### Naming Conventions

| Element | Convention | Example |
|---------|------------|---------|
| Classes | PascalCase | `ObjectTracker`, `FootballVideoProcessor` |
| Functions/variables | snake_case | `process_video`, `obj_tracker` |
| Constants | UPPER_SNAKE_CASE | `MAX_SPEED`, `DEFAULT_BATCH_SIZE` |
| Private methods | _snake_case (leading underscore) | `_preprocess_frame`, `_tracks_mapper` |

### File Organization

```
football_analysis/
├── main.py                    # Entry point
├── config.py                  # Configuration (API keys, paths)
├── requirements.txt          # Dependencies
├── annotation/               # Video annotation components
├── ball_to_player_assignment/ # Ball possession tracking
├── club_assignment/          # Team/jersey color assignment
├── file_writing/             # JSON track output
├── position_mappers/         # 2D field perspective mapping
├── speed_estimation/          # Player speed calculation
├── tracking/                 # Object/keypoint tracking
└── utils/                    # Utility functions
```

### Import Order

Follow this import order within files:

1. **Standard library** - `abc`, `os`, `json`, `typing`, etc.
2. **Third-party** - `cv2`, `numpy`, `torch`, `supervision`, `ultralytics`
3. **Local packages** - `from tracking import ...`, `from utils import ...`

```python
# Example import ordering
import os
import json
from typing import List, Dict, Optional, Tuple
from abc import ABC, abstractmethod

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from sklearn.cluster import KMeans

from tracking import ObjectTracker, KeypointsTracker
from club_assignment import ClubAssigner, Club
from utils import rgb_bgr_converter
```

### Type Hints

Always use type hints for function signatures:

```python
# Good
def process_video(processor, video_source: str = "input_videos/video.mp4", 
                 batch_size: int = 30) -> None:
    """Process video frames."""
    pass

def detect(self, frames: List[np.ndarray]) -> List[Results]:
    """Detect objects in frames."""
    pass
```

Common types used in this project:
- `np.ndarray` - NumPy arrays for images
- `List[np.ndarray]` - List of frames
- `Dict[str, Any]` - Track data dictionaries
- `Tuple[int, int, int]` - BGR color tuples
- `Optional[str]` - Optional string parameters

### Docstrings

Use Google-style docstrings:

```python
def __init__(self, model_path: str, conf: float = 0.5, 
             ball_conf: float = 0.3) -> None:
    """
    Initialize ObjectTracker with detection and tracking.

    Args:
        model_path: Path to the YOLO model weights.
        conf: Confidence threshold for object detection.
        ball_conf: Confidence threshold for ball detection.

    Returns:
        None.
    """
```

### Error Handling

- **Use exceptions for unexpected errors** - Let known conditions fail gracefully
- **Check inputs** - Validate parameters at function entry points
- **Return empty collections** for expected empty results, not None

```python
# Good - return empty dict for no detections
def track(self, detection: Results) -> dict:
    if not detection:
        return {}
    # ... process

# Good - validate inputs
if processor is not None and not isinstance(processor, AbstractVideoProcessor):
    raise ValueError("The processor must be an instance of AbstractVideoProcessor.")
```

### Abstract Classes

Use ABC for interface definitions:

```python
from abc import ABC, abstractmethod
import numpy as np
from typing import Dict

class AbstractAnnotator(ABC):
    
    @abstractmethod
    def annotate(self, frame: np.ndarray, tracks: Dict) -> np.ndarray:
        """
        Annotate frame with tracking data.
        
        Args:
            frame: Input video frame.
            tracks: Tracking data dictionary.
            
        Returns:
            Annotated frame.
        """
        pass
```

### Working with Images

- **Use NumPy arrays** - All image data is `np.ndarray` with shape `(H, W, 3)` in BGR format
- **Use cv2 functions** - OpenCV for all image operations
- **Normalize coordinates** - Scale bounding boxes consistently (code uses 1280x1280 internal, 1920x1080 display)

```python
import cv2
import numpy as np

# Resize frame
resized = cv2.resize(frame, (1280, 1280))

# Extract ROI from bounding box
roi = frame[int(y1):int(y2), int(x1):int(x2)]

# Convert color spaces
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
```

### Constants and Configuration

- **Put magic numbers in constants** at class level
- **Put paths in `config.py`** or as parameters
- **Document configurable parameters** in docstrings

```python
class ObjectTracker(AbstractTracker):
    
    def __init__(self, model_path: str, conf: float = 0.5) -> None:
        # Configuration constants
        self.original_size = (1920, 1080)
        self.internal_size = (1280, 1280)
        self.classes = ['ball', 'goalkeeper', 'player', 'referee']
```

### Threading and Queue

The video processing uses threading - be careful with shared state:

- Use `queue.Queue` for thread-safe communication
- Use `threading.Event` for stop signals
- Always release resources in `finally` blocks

---

## Module-Specific Guidelines

### Tracking Module (`tracking/`)

- Trackers inherit from `AbstractTracker`
- Use `supervision.ByteTrack` for object tracking
- Use YOLO `predict()` for batch inference
- Scale coordinates between internal (1280x1280) and display (1920x1080) resolutions

### Annotation Module (`annotation/`)

- Processors inherit from both `AbstractAnnotator` and `AbstractVideoProcessor`
- Use `annotate()` method for drawing on frames
- Return combined frame (video + projection + overlays)

### Position Mappers (`position_mappers/`)

- Use `cv2.findHomography()` and `cv2.perspectiveTransform()` for field mapping
- Define keypoints in specific order (see `main.py`)

### Club Assignment (`club_assignment/`)

- Use K-Means clustering for jersey color extraction
- Apply HSV green masking to filter field
- Calculate Euclidean distance to club centroids

### Speed Estimation (`speed_estimation/`)

- Calculate Euclidean distance between frames
- Convert pixel distance to meters using field scaling
- Apply smoothing with moving average

---

## Adding New Features

### Checklist

1. **Identify the right module** - Put code in the appropriate package
2. **Follow naming conventions** - Use snake_case for functions/variables
3. **Add type hints** - Complete function signatures
4. **Add docstrings** - Document public APIs
5. **Test locally** - Run `python main.py` to verify
6. **Update README.md** - Document new features if needed

---

## Configuration

API keys and paths go in `config.py` (not committed to git):

```python
ROBOFLOW_API_KEY = 'your_api_key_here'
```

Model weights paths are defined in `main.py`:

```python
obj_tracker = ObjectTracker(
    model_path='models/weights/object-detection.pt',
    conf=0.5
)
```

---

## Common Patterns

### Video Processing Pipeline

```python
# 1. Initialize trackers
obj_tracker = ObjectTracker(model_path, conf)
kp_tracker = KeypointsTracker(model_path, kp_conf)

# 2. Initialize assigners
club_assigner = ClubAssigner(club1, club2)
ball_player_assigner = BallToPlayerAssigner(club1, club2)

# 3. Create processor
processor = FootballVideoProcessor(
    obj_tracker, kp_tracker, club_assigner, ball_player_assigner,
    top_down_keypoints, field_img_path, save_tracks_dir
)

# 4. Process video
process_video(processor, input_video, output_video, batch_size)
```

### Adding a New Tracker

```python
from tracking.abstract_tracker import AbstractTracker
from typing import List
from ultralytics.engine.results import Results
import numpy as np

class NewTracker(AbstractTracker):
    
    def __init__(self, model_path: str, conf: float = 0.5) -> None:
        super().__init__(model_path, conf)
    
    def detect(self, frames: List[np.ndarray]) -> List[Results]:
        return self.model.predict(frames, conf=self.conf)
    
    def track(self, detection: Results) -> dict:
        # Implementation
        return {}
```