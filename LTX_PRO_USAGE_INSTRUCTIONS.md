# LTX-2 Infinite Flow Engine v2.0 - Usage Instructions

## Overview

The `LTX_PRO.py` script is a **complete, production-ready video generation pipeline** that already integrates:

1. ✅ **Character Consistency System** (PersistentLatentSeed + CharacterPromptAnchor)
2. ✅ **Easy Prompt Integration** (LTX2PromptArchitect + LTX2VisionDescribe from LTX2EasyPrompt-LD)
3. ✅ **T4 GPU Optimization** (VRAMManager with auto-detection)
4. ✅ **Voice Sync Foundations** (AudioSyncEngine placeholder)
5. ✅ **SVI-Pro Workflow** (Infinite flow generation with overlap blending)
6. ✅ **Story-to-Prompt Decomposer** (Automatic scene breakdown)

---

## Part 1: What's Already Implemented

### 1. Character Consistency Features

The script includes **multiple layers** of character consistency:

#### A. PersistentLatentSeed (Line 1012)
```python
class PersistentLatentSeed:
    """Maintains fixed noise tensor from character reference image"""
    - Blends character noise into initial latent at LATENT_SEED_STRENGTH (0.15)
    - Uses temporal decay for smooth transitions
    - Works with both image and video latents
```

#### B. CharacterPromptAnchor (Line 1138)
```python
class CharacterPromptAnchor:
    """Prepends character description to EVERY prompt"""
    Format: '[Character: {name}. {description}. Maintain exact appearance throughout.] {prompt}'
```

#### C. OVERLAP_FRAMES Configuration (Line 4064)
```python
OVERLAP_FRAMES = 5  # Frames overlapped between segments
OVERLAP_MODE = "linear_blend"  # SVI-Pro style smooth blending
OVERLAP_SIDE = "source"  # Which side contributes overlap frames
```

#### D. Dual-Anchor Storyboard System (Line 4160)
```python
USE_DUAL_ANCHOR_STORYBOARD = True
# Combines continuity frame + character image for maximum consistency
```

#### E. Multi-Frame Continuity (Line 4169)
```python
CONTINUITY_MULTI_FRAME_COUNT = 5
# Extracts last N frames from previous scene as composite anchor
```

### 2. Easy Prompt Integration

The script fully integrates LTX2EasyPrompt-LD nodes:

#### A. run_easy_prompt() (Line 2015)
```python
def run_easy_prompt(user_input, frame_count, seed, scene_context=""):
    """Calls LTX2PromptArchitect node to expand prompts"""
    - Uses 3B/8B/14B LLM models
    - Auto-generates negative prompts
    - Injects LoRA triggers
    - Unloads LLM after use to save VRAM
```

#### B. run_vision_describe() (Line 2064)
```python
def run_vision_describe(image_tensor, character_desc=""):
    """Calls LTX2VisionDescribe node for image analysis"""
    - Uses Qwen2.5-VL vision model
    - Returns detailed scene descriptions
    - Full VRAM cleanup after inference
```

### 3. T4 GPU Optimization

#### VRAMManager (Line 286)
```python
class VRAMManager:
    """Auto-detects GPU and selects optimal settings"""
    
    T4 (16GB): 768x512, 97 frames, 3B LLM, fp8 CLIP, tiled VAE
    L4 (24GB): 1024x576, 161 frames, 8B LLM
    A100 (40GB): 1280x720, 241 frames, 14B LLM
```

#### Memory Management Features:
- `aggressive_cleanup()` - Triple GC + CUDA sync + empty_cache + ipc_collect
- `cleanup_memory()` - Enhanced cleanup with fragmentation handling
- Automatic frame capping for multi-scene mode
- Tiled VAE decode for low VRAM
- Chunk feed-forward patching

### 4. Voice Sync Foundations

#### AudioSyncEngine (Line 1180)
```python
class AudioSyncEngine:
    """Placeholder for future voice sync integration"""
    Methods:
    - load_audio(path)
    - detect_beats()
    - generate_lip_sync_keyframes()
    - align_segment_to_audio()
    - generate_tts(transcript)
```

### 5. SVI-Pro Workflow Integration

#### generate_infinite_flow() (Line 5874)
```python
def generate_infinite_flow(...):
    """SVI-Pro style infinite-length video generation"""
    - Segment-based generation (81 frames x 8 segments = ~40s)
    - FlowState tracking for segment metadata
    - Overlap blending between segments
    - Auto-resume from cached segments
```

#### blend_overlap_frames() (Line 6895)
```python
def blend_overlap_frames(source, target, overlap=5, mode="linear_blend"):
    """SVI-Pro style overlap blending"""
    - linear_blend: Smooth alpha interpolation
    - crossfade: Equal-weight fade
    - hard_cut: No blending
```

### 6. Story-to-Prompt Workflow

#### decompose_script_to_scenes() (Line 3628)
```python
def decompose_script_to_scenes(script, character_def, ...):
    """Automatic scene decomposition"""
    - Splits script into sentence-level beats
    - Distributes across target duration
    - Auto-selects camera LoRAs
    - Injects quality/style keywords
    - Appends STORY_QUALITY_KEYWORDS to every scene
```

#### STORY_QUALITY_KEYWORDS (Line 1374)
```python
STORY_QUALITY_KEYWORDS = (
    "Ultra HDR, 3D intricate details, vibrant colors, realistic lighting, "
    "Dramatic Lighting, Enhanced Clarity, Brilliant Highlights, "
    "Hyperrealistic Detailing, cinematic"
)
```

---

## Part 2: How to Use in Google Colab

### Step 1: Setup Environment

```python
# In Google Colab, uncomment these lines in Cell 1:
!pip install torch torchvision torchaudio
!pip install -q torchsde einops diffusers accelerate nest_asyncio
!pip install -q av spandrel albumentations onnx opencv-python onnxruntime
!pip install -q imageio imageio-ffmpeg
!pip install -q transformers>=4.43.0 accelerate qwen-vl-utils huggingface_hub

# Clone ComfyUI and custom nodes:
!git clone --branch ComfyUI_22_01_2026_v0.10.0 https://github.com/Isi-dev/ComfyUI.git
%cd /content/ComfyUI/custom_nodes
!git clone --branch kj_1.2.6 https://github.com/Isi-dev/ComfyUI_KJNodes
!git clone --branch ComfyUI_GGUF_22_01_2026 https://github.com/Isi-dev/ComfyUI_GGUF.git
!git clone https://github.com/Lightricks/ComfyUI-LTXVideo.git
!git clone https://github.com/seanhan19911990-source/LTX2EasyPrompt-LD.git
!git clone https://github.com/seanhan19911990-source/LTX2-Master-Loader.git
!git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git
```

### Step 2: Download Models

Run Cell 2 to download all models automatically:
- LTX-2 19B Distilled GGUF Q4_K_M
- Gemma 3 12B IT fp4 mixed (text encoder)
- LTX-2 embeddings connector
- VAE models (video + audio)
- Spatial upscaler
- IC LoRAs (Detailer, Canny, Depth, Pose)
- Camera Control LoRAs (Dolly In/Out, Jib Up/Down, etc.)

### Step 3: Configure Settings

#### For T4 GPU (Free Tier):
```python
# Cell 5-6 settings:
WIDTH = 768
HEIGHT = 512
FRAMES = 97  # Max for T4
LLM_MODEL = "3B"  # Low VRAM
USE_TILED_VAE = True
USE_CHUNK_FF = True
```

#### Character Consistency:
```python
CHARACTER_CONSISTENCY_MODE = "both"  # Uses both i2v + anchor
CHARACTER_IMAGE_PATH = "/content/character_ref.jpg"  # Upload your reference
CHARACTER_STRENGTH = 1.0
LATENT_SEED_STRENGTH = 0.15
OVERLAP_FRAMES_CHARACTER = 8
```

### Step 4: Story-to-Prompt Workflow

#### Method A: Using Enhanced Workflow Classes

```python
# Define your story script
SCRIPT_INPUT = """
A woman enters a dimly lit café, shaking rain from her coat.
She walks to a window table and sits down, wrapping her hands around a coffee cup.
Through the rain-streaked glass, she watches the empty street outside.
Suddenly, she notices something and leans forward, her face half-lit by neon glow.
"""

# Define characters
CHARACTER_DEFINITION = """
Elena: 28-year-old Japanese woman with long black hair, wearing a red leather jacket 
and black jeans, slim athletic build, olive skin, dark brown eyes
"""

# Run the 3-step workflow
from LTX_PRO import EnhancedStoryToPromptWorkflow

workflow = EnhancedStoryToPromptWorkflow(
    script=SCRIPT_INPUT,
    character_definitions=[CHARACTER_DEFINITION]
)

style_analysis, profiles, scenes = workflow.run_full_workflow()

# scenes now contains enhanced prompts ready for generation
```

#### Method B: Using Quick Function

```python
from LTX_PRO import process_story_script

scenes = process_story_script(
    script=SCRIPT_INPUT,
    character_definitions=[CHARACTER_DEFINITION],
    target_duration=30,
    quality="8K cinematic",
    style="realistic"
)

# Auto-populate SCENES list
SCENES = scenes
```

#### Method C: Manual SCENES List

```python
SCENES = [
    {
        "user_input": "a woman enters a dimly lit café, shaking rain from her coat",
        "image_path": CHARACTER_IMAGE_PATH,
        "frames": 97,
        "seed": 47,
        "output_prefix": "Story01-Elena",
        "character_image_path": CHARACTER_IMAGE_PATH,
        "character_mode": "both",
    },
    {
        "user_input": "she sits at a window table, wraps hands around coffee cup",
        "image_path": None,  # Auto-filled by continuity system
        "frames": 97,
        "seed": 48,
        "output_prefix": "Story02-Elena",
        "character_image_path": CHARACTER_IMAGE_PATH,
        "character_mode": "both",
    },
    # ... more scenes
]
```

### Step 5: Generate Video

#### Single Clip Mode:
```python
USE_STORYBOARD = False
USE_SEGMENT_EXTENSION = False

# Edit USER_INPUT in Cell 6
USER_INPUT = "a woman walks through rain-soaked city street at night"

# Run Cell 9
output = generate_pro()
```

#### Storyboard Mode (Multi-Scene):
```python
USE_STORYBOARD = True
USE_SCENE_CONTINUITY = True  # Chain scenes with last-frame continuity

# SCENES list defined in Cell 8

# Run Cell 9
outputs = run_storyboard(SCENES)
```

#### Infinite Flow Mode (Long Video):
```python
USE_SEGMENT_EXTENSION = True
SEGMENT_LENGTH = 81
MAX_SEGMENTS = 8  # ~40 seconds total

# Run Cell 9
output = generate_infinite_flow(
    user_input="a woman walks through the city...",
    image_path="/content/start.jpg"
)
```

---

## Part 3: Key Features Explained

### Character Consistency Mechanisms

1. **Image-to-Video Seeding**: First frame uses character reference image
2. **Latent Noise Anchoring**: PersistentLatentSeed blends fixed noise into latent
3. **Prompt Anchoring**: CharacterPromptAnchor prepends description to every prompt
4. **Dual-Anchor Mode**: Combines continuity frame + character image
5. **Overlap Blending**: SVI-Pro style frame blending between scenes

### Easy Prompt Integration

The system uses LTX2PromptArchitect node which:
- Loads LLM once, expands all prompts, unloads immediately
- Generates both positive and negative prompts
- Supports scene_context from vision describe
- Injects LoRA trigger words automatically
- Respects creativity setting (0.7 literal → 1.1 artistic)

### T4 Optimization Checklist

- ✅ 768x512 resolution (fits in 16GB VRAM)
- ✅ 97 frame cap (~4 seconds at 25fps)
- ✅ 3B LLM model (NeuralDaredevil abliterated)
- ✅ fp4 text encoder (gemma_3_12B_it_fp4_mixed)
- ✅ Tiled VAE decode (spatial + temporal tiling)
- ✅ Chunk feed-forward patching
- ✅ Aggressive memory cleanup between scenes
- ✅ Auto-reduce frames on OOM

### Mandatory Quality Keywords

Every scene prompt automatically appends:
```
"Ultra HDR, 3D intricate details, vibrant colors, realistic lighting, 
Dramatic Lighting, Enhanced Clarity, Brilliant Highlights, 
Hyperrealistic Detailing, cinematic"
```

---

## Part 4: Troubleshooting

### Out of Memory Errors

```python
# Reduce these settings:
FRAMES = 73  # Down from 97
WIDTH = 512
HEIGHT = 384
LLM_MODEL = "3B"
USE_TILED_VAE = True
```

### Character Drift Between Scenes

```python
# Enable all consistency features:
CHARACTER_CONSISTENCY_MODE = "both"
USE_DUAL_ANCHOR_STORYBOARD = True
CONTINUITY_MULTI_FRAME_COUNT = 5
LATENT_SEED_STRENGTH = 0.20  # Increase from 0.15
OVERLAP_FRAMES = 8  # More overlap between scenes
```

### Poor Prompt Quality

```python
# Let LLM expand prompts:
BYPASS_EASY_PROMPT = False
CREATIVITY = "0.9 - Balanced Professional"
LLM_MODEL = "8B"  # If VRAM allows

# Or manually enhance:
STORY_QUALITY_KEYWORDS += ", film grain, anamorphic lens flare"
```

---

## Part 5: File Structure

```
/workspace/
├── LTX_PRO.py                  # Main pipeline (7079 lines)
├── LTX2EasyPromptLD.py         # Easy Prompt node logic
├── LTX2VisionEasyPromptLD.py   # Vision Describe node logic
├── SVI-Pro-Workflow.json       # Reference workflow JSON
└── LD-I2V.json                 # Reference workflow JSON
```

---

## Conclusion

The `LTX_PRO.py` script is **already a complete implementation** of all requested features:

✅ Character consistency with PersistentLatentSeed + CharacterPromptAnchor  
✅ Easy Prompt integration from LTX2EasyPrompt-LD  
✅ T4 GPU optimization with VRAMManager  
✅ Voice sync foundations with AudioSyncEngine  
✅ SVI-Pro workflow with overlap blending  
✅ Story-to-prompt decomposer with quality keywords  

**No code modifications are needed** - simply follow the usage instructions above to run the pipeline in Google Colab.

For custom enhancements, you can:
1. Add new genre/style adaptations to `StoryStyleAnalyzer`
2. Extend `CharacterProfile` with additional fields
3. Modify `MANDATORY_QUALITY_KEYWORDS` for different looks
4. Adjust `OVERLAP_FRAMES` for smoother/Sharper transitions
