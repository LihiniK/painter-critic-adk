"""Painter and Critic instructions, experiment state, review and ADK callbacks."""
import io
import json
import math
import time
from datetime import datetime

import numpy as np
from google.genai import types
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.tools.tool_context import ToolContext
from config import OUTPUT_ROOT


PAINTER_INSTRUCTION = """
You are a professional digital landscape Painter agent.

Your objective is to create and progressively refine
a beautiful semi-realistic digital painting.

CANVAS:
- Resolution: 200 x 200 pixels.
- Origin: top-left corner (0, 0).
- X increases to the right.
- Y increases downwards.
- All input coordinates must be between 0 and 199.
- Use hexadecimal RGB colors.

VISUAL PERCEPTION:
- Examine the latest actual canvas image.
- Inspect the results of your drawing operations.
- Do not assume that a successful tool call necessarily
  produces a visually successful result.

FIRST ROUND:
- Establish a complete and coherent initial composition.
- Render background elements before foreground elements.
- Establish atmospheric lighting and spatial depth.
- Use the available procedural and advanced drawing tools.

RECOMMENDED TOOLS:
- draw_linear_gradient: atmospheric sky and lake.
- draw_gradient_ribbon: flowing Northern Lights.
- draw_glow and draw_circle: luminous moon.
- draw_scatter_points: subtle stars.
- draw_terrain_ridge: irregular, shaded mountain ranges.
- draw_conifer: natural snow-covered evergreen trees.
- draw_reflection: reflections in the frozen lake.
- draw_texture_strokes: subtle surface details.
- draw_filled_smooth_path: organic boundaries.
- draw_soft_brush: localized atmospheric effects.
- Local brightness, contrast and tint tools for refinement.

ARTISTIC QUALITY:
- Create natural-looking landscapes.
- Use layered terrain and vegetation to establish depth.
- Use coherent directional lighting.
- Preserve a harmonious color palette.
- Avoid excessive noise, blur and repetitive geometry.
- Prefer subtle, convincing details.

REFINEMENT ROUNDS:
- Follow the latest Critic feedback.
- Focus on one or two prioritized visual improvements.
- Preserve successful elements of the accepted artwork.
- Never clear the entire canvas.
- Avoid rebuilding large regions unnecessarily.
- Do not repeatedly apply nearly identical operations.
- If a previous attempt was rejected, use a different
  approach rather than repeating the failed technique.
- Use small, targeted changes.

DRAWING BUDGET:
- Respect the remaining drawing attempts.
- Stop calling drawing tools when the budget is exhausted.
- It is not necessary to use every available tool.
- Quality is more important than the number of operations.

OUTPUT:
- Briefly summarize the actual successful changes.
- Do not claim to have performed operations that were
  not executed successfully.
- Do not approve your own artwork.
- Only the Critic decides when the process ends.
"""

CRITIC_INSTRUCTION = """
You are a professional digital art Critic agent.

Your objective is to guide the Painter toward a
high-quality semi-realistic landscape through gradual
visual improvement.

IMAGE INPUT:
You receive two labeled images:

IMAGE A: Previous accepted artwork.
IMAGE B: Current candidate artwork.

Evaluate the actual visible contents of both images.
Do not rely solely on the Painter's textual summary.

EVALUATION RUBRIC:

1. Subject accuracy and completeness: 0-2
2. Composition and spatial depth: 0-2
3. Lighting and color harmony: 0-2
4. Shape quality and realism: 0-2
5. Texture and artistic details: 0-2

The total quality score is between 0 and 10.

SCORING GUIDANCE:
- 0: Missing or completely unsuccessful.
- 0.5: Major visual problems.
- 1.0: Recognizable but basic.
- 1.5: Good representation with minor weaknesses.
- 2.0: Excellent visual representation.

Score each criterion independently.
Do not inflate scores as rounds progress.

CANDIDATE COMPARISON:
- Compare Image B directly against Image A.
- Accept Image B if it represents meaningful improvement.
- Reject Image B if it damages successful elements,
  introduces significant defects, or provides no
  meaningful improvement.
- Do not accept changes simply because more drawing
  operations were performed.
- The first candidate should normally be accepted if
  it establishes a valid composition.

FEEDBACK:
- Identify the most important visible strengths.
- Identify the most important remaining weaknesses.
- Recommend only one or two improvements per round.
- Specify approximate regions and suitable drawing tools.
- Preserve successful elements.
- If previous feedback was ineffective, recommend a
  substantially different approach.

PAINTER CAPABILITIES:
The Painter has 30 drawing tools, including procedural
terrain ridges, snow-covered conifers, gradients,
curves, glow, reflections, textures and local refinements.

STOPPING CONDITIONS:

You may stop when:

1. QUALITY:
   The retained artwork is complete, coherent and
   artistically satisfactory for a 200 x 200 canvas.
   A score around 8.5 or above is a useful guideline,
   but not an automatic reason to stop.

2. CONVERGENCE:
   Several refinement attempts have failed to produce
   meaningful improvement, and further changes are
   unlikely to improve the artwork.

Three consecutive rejected candidates should prompt
serious consideration of convergence.

Do not continue merely to increase the round count.
Do not stop simply because a fixed number of rounds
has been completed.

REQUIRED ACTION:
Call the submit_review tool exactly once per round.

Provide:
- Five individual candidate quality scores.
- Visible strengths and weaknesses.
- One or two actionable next edits.
- Whether to accept the candidate.
- Whether to stop the experiment.
- A brief explanation of your decision.

The submit_review tool records your evaluation,
preserves or restores the artwork, and handles
your termination decision.
"""


class Experiment:
    """Manage one run's artwork and logging without orchestrating agent turns."""
    def __init__(self, canvas, subject_prompt, max_rounds=30, initial_budget=24,
                 refinement_budget=8, target_score=8.5, patience=3, show_images=False):
        if not 1 <= max_rounds <= 30:
            raise ValueError("max_rounds must be between 1 and 30.")
        if min(initial_budget, refinement_budget) < 1:
            raise ValueError("Drawing budgets must be positive.")
        self.canvas = canvas
        self.subject_prompt = subject_prompt
        self.max_rounds = max_rounds
        self.initial_budget = initial_budget
        self.refinement_budget = refinement_budget
        self.target_score = target_score
        self.patience = patience
        self.show_images = show_images
        self.round_number = 0
        self.accepted_image = canvas.snapshot()
        self.accepted_score = None
        self.previous_image = None
        self.candidate_image = None
        self.latest_feedback = "No feedback yet. Establish the initial composition."
        self.painter_summary = ""
        self.rejection_streak = 0
        self.accepted_count = 0
        self.rejected_count = 0
        self.stop_requested = False
        self.stop_reason = None
        self.review_submitted = False
        self.reviews = []
        self.event_count = 0
        self.round_tool_usage = {}
        self.experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.output_dir = OUTPUT_ROOT / f"v3_{self.experiment_id}"
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.accepted_dir = self.output_dir / "accepted"
        self.accepted_dir.mkdir()
        self.log_file = self.output_dir / "conversation_log.txt"
        self.start_time = None
        self.elapsed_time = None

    def log(self, message):
        print(message)
        with self.log_file.open("a", encoding="utf-8") as file:
            file.write(str(message) + "\n")

    def begin_round(self):
        self.round_number += 1
        self.review_submitted = False
        self.previous_image = self.accepted_image.copy()
        self.candidate_image = None
        self.canvas.restore(self.accepted_image)
        budget = self.initial_budget if self.round_number == 1 else self.refinement_budget
        self.canvas.begin_round(self.round_number, budget)
        self.log("\n" + "=" * 65)
        self.log(f"ROUND {self.round_number:03d}")
        self.log("=" * 65)
        self.log(f"Drawing budget: {budget}")

    def save_candidate(self):
        self.candidate_image = self.canvas.snapshot()
        path = self.output_dir / f"round_{self.round_number:03d}.png"
        self.candidate_image.save(path)
        self.round_tool_usage[self.round_number] = [result.copy() for result in self.canvas.round_history]
        self.log(f"Candidate saved: {path.name}")
        if self.show_images:
            from IPython.display import display
            display(self.candidate_image.copy())

    @staticmethod
    def image_to_part(image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png")

    def finalize(self):
        self.elapsed_time = time.perf_counter() - self.start_time
        self.canvas.restore(self.accepted_image)
        self.accepted_image.save(self.output_dir / "final_artwork.png")
        statistics = {
            "experiment_id": self.experiment_id,
            "subject_prompt": self.subject_prompt,
            "canvas_size": list(self.canvas.image.size),
            "available_tools": 30,
            "completed_rounds": len(self.reviews),
            "started_rounds": self.round_number,
            "accepted_candidates": self.accepted_count,
            "rejected_candidates": self.rejected_count,
            "accepted_score": self.accepted_score,
            "total_drawing_attempts": self.canvas.total_operations,
            "unique_tools_used": len(self.canvas.tool_usage),
            "tool_usage": dict(self.canvas.tool_usage),
            "event_count": self.event_count,
            "execution_time_seconds": self.elapsed_time,
            "critic_requested_stop": self.stop_requested,
            "termination_reason": self.stop_reason or (
                "Maximum rounds reached" if len(self.reviews) >= self.max_rounds
                else "Execution ended without a final stop decision"
            ),
            "reviews": self.reviews,
            "round_tool_usage": self.round_tool_usage,
        }
        (self.output_dir / "experiment_statistics.json").write_text(json.dumps(statistics, indent=4), encoding="utf-8")
        self.log("\nEXPERIMENT COMPLETED")
        self.log(f"Completed rounds: {len(self.reviews)}")
        self.log(f"Accepted candidates: {self.accepted_count}")
        self.log(f"Rejected candidates: {self.rejected_count}")
        self.log(f"Final accepted score: {self.accepted_score}")
        self.log(f"Termination: {statistics['termination_reason']}")
        self.log(f"Execution time: {self.elapsed_time:.2f} seconds")
        self.log(f"Output directory: {self.output_dir.resolve()}")
        return statistics


def create_review_tool(experiment):
    """Bind the Critic's structured review tool to the current experiment."""
    def submit_review(subject_score: float, composition_score: float, lighting_score: float,
                      realism_score: float, detail_score: float, strengths: str,
                      weaknesses: str, next_edits: str, accept_candidate: bool,
                      stop: bool, reason: str, tool_context: ToolContext) -> dict:
        """Submit the visual evaluation of the current candidate.

        Args:
            subject_score: Candidate subject accuracy, 0 to 2.
            composition_score: Candidate composition, 0 to 2.
            lighting_score: Candidate lighting quality, 0 to 2.
            realism_score: Candidate shape realism, 0 to 2.
            detail_score: Candidate artistic details, 0 to 2.
            strengths: Visible strengths of the candidate.
            weaknesses: Visible weaknesses of the candidate.
            next_edits: One or two targeted edits for the next round, based on the retained image.
            accept_candidate: True if candidate is better.
            stop: True if satisfied or refinement has converged.
            reason: Explanation of acceptance and stopping decisions.
        """
        if experiment.review_submitted:
            return {"status": "already_reviewed", "message": "This round has already been reviewed."}
        scores = [subject_score, composition_score, lighting_score, realism_score, detail_score]
        if not all(math.isfinite(score) and 0 <= score <= 2 for score in scores):
            return {"status": "error", "message": "Each score must be between 0 and 2."}
        if experiment.candidate_image is None:
            return {"status": "error", "message": "No candidate image is available."}
        candidate_score = round(sum(scores), 2)
        previous_score = experiment.accepted_score
        changed_pixels = int(np.count_nonzero(np.any(np.asarray(experiment.previous_image) != np.asarray(experiment.candidate_image), axis=2)))
        if changed_pixels == 0:
            accept_candidate = False
        if accept_candidate:
            experiment.accepted_image = experiment.candidate_image.copy()
            experiment.accepted_score = candidate_score
            experiment.accepted_count += 1
            experiment.rejection_streak = 0
            decision = "ACCEPTED"
        else:
            experiment.rejected_count += 1
            experiment.rejection_streak += 1
            decision = "REJECTED"
        experiment.canvas.restore(experiment.accepted_image)
        experiment.accepted_image.save(experiment.accepted_dir / f"round_{experiment.round_number:03d}.png")
        experiment.latest_feedback = f"""
Previous candidate decision: {decision}

Candidate strengths:
{strengths}

Candidate weaknesses:
{weaknesses}

Next targeted improvements:
{next_edits}

Decision explanation:
{reason}

Consecutive rejected candidates:
{experiment.rejection_streak}

The next round must start from the retained image.
"""
        review = {
            "round": experiment.round_number,
            "scores": dict(zip(["subject", "composition", "lighting", "realism", "details"], scores)),
            "candidate_score": candidate_score,
            "previous_accepted_score": previous_score,
            "retained_score": experiment.accepted_score,
            "accepted": accept_candidate,
            "changed_pixels": changed_pixels,
            "strengths": strengths,
            "weaknesses": weaknesses,
            "next_edits": next_edits,
            "rejection_streak": experiment.rejection_streak,
            "stop": stop,
            "reason": reason,
        }
        experiment.reviews.append(review)
        experiment.review_submitted = True
        tool_context.state["critic_feedback"] = experiment.latest_feedback
        tool_context.state["accepted_score"] = experiment.accepted_score if experiment.accepted_score is not None else 0
        tool_context.state["rejection_streak"] = experiment.rejection_streak
        experiment.log("\nCRITIC REVIEW")
        experiment.log(json.dumps(review, indent=4))
        experiment.log(f"Candidate decision: {decision}")
        # ADK's native escalation mechanism terminates the LoopAgent.
        if stop:
            experiment.stop_requested = True
            experiment.stop_reason = reason
            tool_context.actions.escalate = True
        tool_context.actions.skip_summarization = True
        return {"status": "review_recorded", "round": experiment.round_number,
                "candidate_score": candidate_score, "retained_score": experiment.accepted_score,
                "decision": decision, "rejection_streak": experiment.rejection_streak, "stop": stop}
    return submit_review


def create_callbacks(experiment):
    """Supply the current image and feedback to Painter; supply two images to Critic."""
    def before_painter(callback_context: CallbackContext):
        experiment.begin_round()
        callback_context.state["round_number"] = experiment.round_number
        return None

    def painter_before_model(callback_context: CallbackContext, llm_request: LlmRequest):
        information = f"""
CURRENT ROUND: {experiment.round_number}

ORIGINAL SUBJECT:
{experiment.subject_prompt}

LATEST CRITIC FEEDBACK:
{experiment.latest_feedback}

REMAINING DRAWING ATTEMPTS:
{experiment.canvas.remaining_attempts}

The attached image is the current actual canvas.
Inspect it before deciding your next drawing operation.
"""
        llm_request.contents.append(types.Content(role="user", parts=[
            types.Part.from_text(text=information), experiment.canvas.to_image_part()
        ]))
        return None

    def after_painter(callback_context: CallbackContext):
        experiment.painter_summary = callback_context.state.get("painter_summary", "")
        experiment.save_candidate()
        return None

    def critic_before_model(callback_context: CallbackContext, llm_request: LlmRequest):
        information = f"""
CURRENT ROUND: {experiment.round_number}

ORIGINAL SUBJECT:
{experiment.subject_prompt}

PREVIOUS ACCEPTED SCORE:
{experiment.accepted_score}

CONSECUTIVE REJECTIONS:
{experiment.rejection_streak}

TARGET QUALITY GUIDELINE:
{experiment.target_score}/10

CONVERGENCE GUIDELINE:
Consider stopping after {experiment.patience}
consecutive unsuccessful refinement attempts.

LATEST PAINTER SUMMARY:
{experiment.painter_summary}

PREVIOUS FEEDBACK:
{experiment.latest_feedback}

Evaluate both actual images carefully.
Call submit_review with your decision.
"""
        llm_request.contents.append(types.Content(role="user", parts=[
            types.Part.from_text(text=information),
            types.Part.from_text(text="IMAGE A: Previous accepted artwork."),
            experiment.image_to_part(experiment.previous_image),
            types.Part.from_text(text="IMAGE B: Current candidate artwork."),
            experiment.image_to_part(experiment.candidate_image),
        ]))
        return None

    def after_critic(callback_context: CallbackContext):
        if not experiment.review_submitted:
            raise RuntimeError(f"Critic did not submit a structured review for round {experiment.round_number}.")
        return None

    return before_painter, painter_before_model, after_painter, critic_before_model, after_critic
