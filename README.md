# Assignment 3: Painter–Critic Agent with Google ADK

A multimodal multi-agent system that creates and iteratively refines a digital painting using Google Agent Development Kit (ADK), Gemma 4 31B, Pillow and NumPy.

![Final artwork](outputs/v3/final_artwork.png)

*Final retained painting from the standalone experiment (19 rounds, 200 × 200 pixels).*

## 1. Overview

The objective is to investigate how two autonomous agents can collaborate to generate a digital drawing through visual feedback. The Painter creates artwork on a blank 200 × 200 RGB canvas using drawing tools. The Critic examines the rendered image, identifies strengths and weaknesses, and recommends specific changes. The Painter uses this feedback in subsequent rounds.

Both agents are ADK `LlmAgent` instances using Gemma 4 31B through the `LiteLlm` integration. ADK's `LoopAgent` controls the alternating turns. The process ends when the Critic requests termination or the maximum of 30 rounds is reached.


## Assignment Deliverables

All required assignment deliverables are included in this repository.

| Deliverable | File or Location |
|---|---|
| Complete executable Python implementation | [main.py](main.py) |
| Painter and Critic agent implementation | [agents.py](agents.py) |
| Canvas and 30 drawing tools | [drawing_tools.py](drawing_tools.py) |
| Model and experiment configuration | [config.py](config.py) |
| Pinned dependencies | [requirements.txt](requirements.txt) |
| Full Painter–Critic conversation log | [conversation_log.txt](outputs/v3/conversation_log.txt) |
| All 19 intermediate artwork images | [Experiment outputs](outputs/v3/) |
| Final retained artwork | [final_artwork.png](outputs/v3/final_artwork.png) |
| Experiment statistics | [experiment_statistics.json](outputs/v3/experiment_statistics.json) |
| Quality progression graph | [quality_progression.png](outputs/v3/quality_progression.png) |
| Executed Jupyter Notebook and testing evidence | [test_submission.ipynb](test_submission.ipynb) |

### Full Painter–Critic Conversation Log

The complete conversation between the Painter and Critic agents across all 19 iterations is available here:

**[View the full conversation log](outputs/v3/conversation_log.txt)**

The log was automatically recorded during the standalone program execution and includes:

- Painter drawing tool calls and arguments.
- Drawing tool responses, including successful and failed operations.
- Painter descriptions of the implemented refinements.
- Critic evaluations and structured quality scores.
- Critic strengths, weaknesses and recommendations.
- Candidate acceptance and rejection decisions.
- Retained artwork scores and rejection streaks.
- Autonomous termination decision and final experiment summary.

The complete log is provided rather than a selected or shortened transcript.


## 2. Drawing subject

I chose a Finnish winter landscape at night because it combines natural shapes, atmospheric lighting, vegetation, snow and reflections. These features provide opportunities to evaluate both the initial composition and the effectiveness of iterative refinement.

### Original subject prompt

```text
Create a beautiful semi-realistic digital painting
of a Finnish winter landscape at night.

The scene should contain:

1. A deep blue night sky with subtle stars.

2. Flowing green and turquoise Northern Lights
   with luminous edges and natural curved ribbons.

3. A bright moon with a soft atmospheric halo.

4. Snow-covered mountains with irregular ridges,
   directional lighting, realistic shadows and
   visible geological details.

5. Natural-looking evergreen pine trees with
   layered foliage and snow-covered branches.

6. A frozen lake with subtle reflections,
   realistic ice textures and natural shoreline details.

ARTISTIC STYLE:

- Semi-realistic digital landscape painting.
- Atmospheric lighting.
- Natural organic shapes.
- Harmonious colors.
- Clear foreground, middle ground and background.
- Balanced composition.
- Subtle textures and convincing spatial depth.

Avoid:

- Repetitive geometric triangles.
- Excessive random noise.
- Floating geometric objects.
- Overly blurred vegetation.
- Unnecessary overpainting.
- Harsh and unnatural color transitions.

The final artwork should feel peaceful,
immersive, atmospheric and visually coherent.
```

## 3. System architecture and design pattern

The implementation follows the **Evaluator–Optimizer design pattern**. The Painter acts as the optimizer by generating and refining the artwork, while the Critic acts as the evaluator by assessing visual quality and supplying actionable feedback. This pattern is suitable because painting is an iterative task, and a separate evaluation agent can identify weaknesses that the generating agent may overlook.

| Component | Responsibility |
| --- | --- |
| Painter (`LlmAgent`) | Inspect the canvas, select drawing tools and parameters, create the initial composition and refine it using the latest feedback. |
| Critic (`LlmAgent`) | Compare the previous accepted image and current candidate, score visual quality, recommend edits, accept or reject the candidate and decide when to stop. |
| `LoopAgent` | Execute one Painter turn followed by one Critic turn per round, up to 30 rounds. |
| `Canvas` and `Experiment` | Manage pixels, snapshots, drawing budgets, feedback, files and statistics. These are Python utilities, not additional AI agents. |

```mermaid
flowchart TD
    A[Subject prompt and blank canvas] --> B[Painter: inspect and draw]
    B --> C[Save candidate PNG]
    C --> D[Critic: compare previous and current images]
    D --> E{Accept candidate?}
    E -->|Yes| F[Retain candidate]
    E -->|No| G[Restore previous accepted image]
    F --> H{Critic stops or 30 rounds reached?}
    G --> H
    H -->|No: feedback and retained canvas| B
    H -->|Yes| I[Save final retained artwork]
```

### ADK-native orchestration

The root agent is constructed with `sub_agents=[painter_agent, critic_agent]` and `max_iterations=30`. The program invokes `runner.run_async()` only once. The asynchronous iteration over returned events records agent messages and tool calls; it does not manually schedule agent turns. Each round consists of one Painter turn (which may contain several drawing tool calls) and one Critic turn.

### Multimodal communication

The agents receive actual PNG image bytes encoded as `google.genai.types.Part` objects with MIME type `image/png`. ADK before-model callbacks attach these image parts to the model request. LiteLLM forwards the multimodal request to the OpenAI-compatible endpoint.

- The Painter receives the latest canvas before model inference, including after drawing operations, together with the subject, remaining drawing budget and latest Critic feedback.
- The Critic receives two labeled images: Image A (the previous accepted artwork) and Image B (the current candidate). It is instructed to assess visible content rather than relying on the Painter's textual summary.

The Critic's structured feedback is stored by the experiment controller and in ADK session state. The next Painter turn starts from the retained canvas and receives the latest feedback.

## 4. Drawing tools and design decisions

The Painter has 30 parameterized drawing tools. They modify pixels using Pillow, NumPy and mathematical rendering operations. The tools support drawing multiple pixels per operation rather than requiring individual pixel placement.

| Category | Tools | Reason for inclusion |
| --- | --- | --- |
| Basic geometry (6) | `fill_canvas`, `draw_line`, `draw_rectangle`, `draw_circle`, `draw_ellipse`, `draw_polygon` | Flexible construction of basic shapes, backgrounds and details. |
| Curves and organic shapes (6) | `draw_polyline`, `draw_bezier_curve`, `draw_spline`, `draw_filled_smooth_path`, `draw_arc`, `draw_rounded_rectangle` | Smooth boundaries, natural shorelines and curved features. |
| Lighting and blending (6) | `draw_linear_gradient`, `draw_radial_gradient`, `draw_transparent_polygon`, `draw_soft_brush`, `draw_glow`, `draw_shaded_polygon` | Atmospheric lighting, transparency, shadows and smooth colour transitions. |
| Textures and details (4) | `add_noise_texture`, `draw_scatter_points`, `draw_texture_strokes`, `draw_stippling` | Stars, surface variation, geological details and ice textures. |
| Atmospheric effects (3) | `draw_gradient_ribbon`, `blur_region`, `draw_reflection` | Luminous aurora ribbons, atmospheric softness and faded, distorted reflections. |
| Procedural natural structures (2) | `draw_conifer`, `draw_terrain_ridge` | More convincing evergreen foliage and shaded, irregular terrain than simple triangles. |
| Local refinement (3) | `adjust_brightness`, `adjust_contrast`, `apply_color_tint` | Targeted visual adjustments without reconstructing the entire scene. |

Earlier development experiments showed that simple geometric tools alone made it difficult to represent natural mountains and pine trees. The procedural tools were therefore introduced to render individual structures with controllable sizes, positions, colours, roughness, snow coverage and random seeds. They do not generate a predefined complete painting. The Painter selects the composition, rendering order, tools and parameters autonomously.

### Canvas management

The shared canvas and saved artwork remain 200 × 200 RGB pixels. Selected drawing operations use temporary supersampled layers (3× scale), which are downsampled and composited onto the canvas to smooth edges. Parameter validation rejects invalid coordinates and other invalid inputs. Failed operations restore the pre-operation image. Each operation reports its status, changed-pixel count and remaining drawing attempts.

The initial round has a budget of 24 drawing attempts; later rounds have 8 attempts each. Failed attempts count toward the budget. Full-canvas filling is restricted to the initial round. These choices aim to discourage excessive overpainting while allowing targeted refinement.

## 5. Critic evaluation, rollback and stopping

The Critic evaluates the candidate using five criteria, each scored from 0 to 2:

| Criterion | Maximum score |
| --- | ---: |
| Subject accuracy and completeness | 2 |
| Composition and spatial depth | 2 |
| Lighting and colour harmony | 2 |
| Shape quality and realism | 2 |
| Texture and artistic details | 2 |
| **Total** | **10** |

The Critic calls `submit_review` with the five scores, visible strengths and weaknesses, one or two targeted edits, an acceptance decision, a stopping decision and a justification. The controller validates the scores and records the review.

Before each Painter turn, the previously accepted artwork is preserved. The candidate PNG is saved before the Critic evaluates it. If accepted, the candidate becomes the retained artwork; if rejected, the previous artwork is restored. Identical images cannot be accepted as new improvements. Both candidate and retained images are saved, including unsuccessful candidates.

The Critic controls early termination through ADK's native `tool_context.actions.escalate = True` mechanism. A quality score around 8.5/10 and three consecutive rejected candidates are guidance for the Critic, not automatic stopping conditions. There is no minimum-round restriction. Otherwise, `LoopAgent` stops at the 30-round limit.

The controller follows the Critic's explicit acceptance decision rather than imposing a monotonically increasing score. As discussed in the observations, this means the retained image is not necessarily the highest-scoring image in the entire history.

## 6. Installation and execution

### Prerequisites

- Python 3.11 or newer (the implementation was tested with Python 3.11.18).
- A valid API key for one of the assignment's Gemma 4 31B endpoints.
- University network or VPN access if using Lehmus.

From the repository root, create a virtual environment if needed:

```bash
python -m venv .venv
```

Activate it on Windows (Command Prompt):

```bat
.venv\Scripts\activate.bat
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

An existing compatible Conda environment can also be used. Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import google.adk; print(google.adk.__version__)"
```

The assignment-required versions are pinned to `google-adk==2.14.1` and `litellm==1.109.1`. The expected ADK version is `2.14.1`.


### Model configuration

The implementation uses the Gemma 4 31B model through the AWS Bedrock endpoint provided by the lecturer.

Create a local `.env` file using `.env.example` as a template and replace the placeholder with a valid API key.

```env
MODEL_ID=google.gemma-4-31b
API_BASE_URL=https://bedrock-mantle.eu-central-1.api.aws/openai/v1
AWS_BEARER_TOKEN_BEDROCK=YOUR_API_KEY
```

This configuration was used for all reported results of the final standalone experiment.

The temporary AWS API key has a limited validity period. Obtain a valid replacement from the lecturer if necessary.

API credentials are not included in this repository. Do not commit the `.env` file or expose credentials in notebook cells or outputs.

### Run the standalone application

```bash
python main.py
```

No manual drawing or interaction is required after starting the program. It creates a new blank canvas and automatically saves its results to a uniquely named directory under `outputs/`. Existing experiment outputs are preserved.

The `LoopAgent` deprecation warning is expected with ADK 2.14.1 and is explicitly permitted by the assignment. Model responses may differ between runs even with fixed procedural rendering seeds.

### Run the testing notebook (optional)

Open `test_submission.ipynb` in VS Code with the Jupyter extension or a compatible Jupyter environment. Select the Python kernel containing the dependencies. If necessary, install `ipython` and `ipykernel` in that environment. Restart the kernel and execute the cells sequentially. If the notebook contains local Windows paths, adjust the project path to your checkout before running. Configure `.env` first; the notebook is not required for standalone execution.

## 7. Experimental results

The final standalone Python implementation was executed on 11 December 2026 from a fresh Jupyter kernel in a separate Python process. The process completed with exit code 0.

| Metric | Result |
| --- | ---: |
| Canvas resolution | 200 × 200 RGB |
| Available drawing tools | 30 |
| Drawing tools successfully tested during development | 30 |
| Unique drawing tools used in this experiment | 13 |
| Total drawing attempts | 78 |
| Completed rounds | 19 |
| Accepted candidates | 11 |
| Rejected candidates | 8 |
| Initial Critic score | 6.5/10 |
| Final retained score | 8.5/10 |
| Net score increase | 2.0 points |
| Execution time | 386.95 seconds |
| Process exit code | 0 |
| Critic-controlled termination | Yes |

### Round-by-round evaluation

| Round | Candidate score (/10) | Retained score (/10) | Decision |
| ---: | ---: | ---: | --- |
| 1 | 6.5 | 6.5 | Accepted |
| 2 | 7.5 | 7.5 | Accepted |
| 3 | 7.5 | 7.5 | Accepted |
| 4 | 7.5 | 7.5 | Rejected |
| 5 | 7.5 | 7.5 | Accepted |
| 6 | 7.5 | 7.5 | Rejected |
| 7 | 7.5 | 7.5 | Rejected |
| 8 | 7.5 | 7.5 | Accepted |
| 9 | 6.0 | 7.5 | Rejected |
| 10 | 7.5 | 7.5 | Accepted |
| 11 | 6.0 | 7.5 | Rejected |
| 12 | 7.5 | 7.5 | Accepted |
| 13 | 6.0 | 6.0 | Accepted |
| 14 | 6.0 | 6.0 | Rejected |
| 15 | 6.5 | 6.5 | Accepted |
| 16 | 8.5 | 8.5 | Accepted |
| 17 | 6.0 | 8.5 | Rejected |
| 18 | 5.5 | 8.5 | Rejected |
| 19 | 8.5 | 8.5 | Accepted — Stop |

### Artwork progression

All 19 candidate images are included in the documented experiment, including rejected candidates. Selected stages are shown below.

| Round 1 — initial composition | Round 3 — additional trees and ice details | Round 5 — stronger textures |
| --- | --- | --- |
| ![Round 1](outputs/v3/round_001.png) | ![Round 3](outputs/v3/round_003.png) | ![Round 5](outputs/v3/round_005.png) |

| Round 9 — rejected refinement | Round 16 — improved depth | Round 19 — final accepted candidate |
| --- | --- | --- |
| ![Round 9](outputs/v3/round_009.png) | ![Round 16](outputs/v3/round_016.png) | ![Round 19](outputs/v3/round_019.png) |

### Quality progression

![Candidate and retained quality scores](outputs/v3/quality_progression.png)

Candidate scores describe the Critic's assessment of each newly generated image. Retained scores describe the currently accepted artwork. These are subjective model evaluations, not independent human assessments. An equal score does not necessarily mean that two images are identical.

## 8. Observations

### What went well

The initial round established a recognizable winter landscape with a dark sky, stars, moon, aurora, snowy mountains, conifers and a reflective lake. The Critic identified the straight shoreline and sparse vegetation, and the Painter responded by adding irregular snowbanks, more trees and ice details in subsequent rounds. This demonstrates that visual feedback influenced the drawing process.

The procedural terrain and conifer tools made natural structures more convincing than the basic geometric approach used during development. In round 16, the Painter re-rendered the mountains with greater roughness and added larger foreground trees, improving the composition's spatial depth. The Critic's score increased to 8.5/10.

The rejection and rollback mechanism was exercised in the live experiment. For example, rounds 17 and 18 received candidate scores of 6.0 and 5.5, respectively, but were rejected, leaving the retained score at 8.5. All 19 round images, the final artwork, the conversation log and the statistics were saved and verified. The Critic terminated autonomously in round 19 rather than reaching the 30-round limit.

### What went wrong

- **Invalid tool arguments:** The Painter occasionally used coordinate 200, although valid coordinates range from 0 to 199. Validation returned an error instead of crashing the program, and the Painter corrected its arguments.
- **Unwanted connecting strokes:** The Painter attempted to highlight separate trees using a single soft-brush path. Because this tool connects consecutive points, it produced bright lines across the lake instead of isolated highlights. The Critic rejected several affected candidates.
- **Repeated feedback and limited progress:** The score remained at 7.5 for many rounds. Some restoration attempts repeated earlier operations even though rejected candidates had already been rolled back. Several rounds produced only minor changes. Rectangular texture regions could also introduce strokes outside the intended mountain surfaces.
- **Inconsistent evaluation:** In round 13, the Critic accepted a candidate scored at 6.0 despite the previous retained score being 7.5. Acceptance and numerical scoring are not always consistent. The rollback mechanism protects against rejected changes, but does not guarantee monotonically improving quality.
- **Remaining artistic limitations:** The mountain contours are still somewhat geometric, the ice reflections are soft, and tree lighting lacks realistic detail. The final score of 8.5 is the Critic's judgment rather than an objective measure of realism.

### Why the Critic stopped

In round 19, the Painter restored the lake and foreground conifers to a composition similar to the successful round 16 state. The Critic judged the result to be complete and visually coherent at the given resolution. It also concluded that repeated attempts to improve rim lighting had caused regressions and that further refinement was unlikely to help. It therefore accepted the candidate and requested termination on the basis of satisfactory quality and convergence.

## 9. Development, testing and reproducibility

The implementation was developed incrementally in Jupyter Notebook. Model connectivity, multimodal image understanding, tool calling, canvas management, all 30 drawing tools and image restoration were tested during development. Manual graphics tests were used only to verify rendering capabilities; the autonomous experiment began from a blank canvas and did not use a manually constructed landscape as input.

The final implementation was organized into four standalone Python modules. The supplementary `test_submission.ipynb` records the final verification process: package versions, Python syntax, module imports, drawing-tool registration, a drawing and rollback test, PNG encoding, independent execution of `main.py`, and inspection and verification of the generated outputs. The final standalone run exited successfully. The notebook is supplementary; the Python scripts are the executable submission.

Possible future improvements include separate tools for continuous brush paths and isolated brush stamps, object-aware masks for local texturing, better spatial reasoning, more consistent acceptance decisions and independent human evaluation. The experiment demonstrates the behaviour of one run, not guaranteed performance across all subjects or future model responses.

## 10. Repository structure and deliverables

```text
assignment3_submission/
├── main.py                         # Agent creation and ADK execution
├── agents.py                       # Instructions, callbacks, reviews and experiment management
├── drawing_tools.py                # Canvas and 30 drawing tools
├── config.py                       # Model configuration, prompt and parameters
├── test_submission.ipynb      # Supplementary verification notebook
├── requirements.txt                # Dependencies with required pinned versions
├── README.md
├── .env.example                    # Credential-free configuration template
├── .gitignore
└── outputs/
    └── v3/
        ├── round_001.png ... round_019.png
        ├── accepted/               # Retained image after each review
        ├── final_artwork.png
        ├── conversation_log.txt
        ├── experiment_statistics.json
        └── quality_progression.png
```

The submitted experiment includes the following files:

- [All round images and retained snapshots](outputs/v3)
- [Final retained artwork](outputs/v3/final_artwork.png)
- [Full Painter–Critic conversation log](outputs/v3/conversation_log.txt) (agent messages, tool arguments, tool results and structured Critic feedback)
- [Experiment statistics](outputs/v3/experiment_statistics.json)
- [Quality progression graph](outputs/v3/quality_progression.png)

## References

- [Google Agent Development Kit documentation](https://google.github.io/adk-docs/)
- [LiteLLM documentation](https://docs.litellm.ai/)
- [Pillow documentation](https://pillow.readthedocs.io/)
- [NumPy documentation](https://numpy.org/doc/)
