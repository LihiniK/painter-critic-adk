"""Assignment 3: run the autonomous Painter-Critic system with `python main.py`."""
import asyncio
import random
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from google.adk.agents import LlmAgent, LoopAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

from config import (WIDTH, HEIGHT, SUPERSAMPLING, MAX_ROUNDS,
                    INITIAL_DRAWING_BUDGET, REFINEMENT_DRAWING_BUDGET,
                    TARGET_SCORE, PATIENCE, SEED, SUBJECT_PROMPT, create_model)
from drawing_tools import Canvas, create_drawing_tools
from agents import (PAINTER_INSTRUCTION, CRITIC_INSTRUCTION, Experiment,
                    create_review_tool, create_callbacks)


def save_quality_plot(experiment):
    """Save candidate and retained quality scores after the experiment."""
    rounds = [review["round"] for review in experiment.reviews]
    candidate_scores = [review["candidate_score"] for review in experiment.reviews]
    retained_scores = [review["retained_score"] if review["retained_score"] is not None else float("nan")
                       for review in experiment.reviews]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rounds, candidate_scores, marker="o", label="Candidate artwork")
    ax.plot(rounds, retained_scores, marker="s", label="Retained artwork")
    ax.set(xlabel="Round", ylabel="Critic quality score", title="Painter-Critic Iterative Improvement",
           ylim=(0, 10.5), xticks=rounds)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(experiment.output_dir / "quality_progression.png", dpi=150)
    plt.close(fig)


async def main():
    random.seed(SEED)
    np.random.seed(SEED)
    model = create_model()
    canvas = Canvas(width=WIDTH, height=HEIGHT, supersampling=SUPERSAMPLING)
    drawing_tools = create_drawing_tools(canvas)
    experiment = Experiment(canvas=canvas, subject_prompt=SUBJECT_PROMPT, max_rounds=MAX_ROUNDS,
                            initial_budget=INITIAL_DRAWING_BUDGET, refinement_budget=REFINEMENT_DRAWING_BUDGET,
                            target_score=TARGET_SCORE, patience=PATIENCE)
    before_painter, painter_before_model, after_painter, critic_before_model, after_critic = create_callbacks(experiment)
    submit_review = create_review_tool(experiment)

    painter_agent = LlmAgent(
        name="Painter", model=model,
        description="Creates and progressively refines semi-realistic digital artwork.",
        instruction=PAINTER_INSTRUCTION, tools=drawing_tools,
        before_agent_callback=before_painter, before_model_callback=painter_before_model,
        after_agent_callback=after_painter, output_key="painter_summary",
        disallow_transfer_to_parent=True, disallow_transfer_to_peers=True,
    )
    critic_agent = LlmAgent(
        name="Critic", model=model,
        description="Compares artwork candidates, provides visual feedback and decides when to stop.",
        instruction=CRITIC_INSTRUCTION, tools=[submit_review],
        before_model_callback=critic_before_model, after_agent_callback=after_critic,
        disallow_transfer_to_parent=True, disallow_transfer_to_peers=True,
    )
    root_agent = LoopAgent(name="PainterCriticV3", description="Iterative visual evaluator-optimizer workflow.",
                           sub_agents=[painter_agent, critic_agent], max_iterations=MAX_ROUNDS)

    app_name = "painter_critic_v3"
    user_id = "user1"
    runner = InMemoryRunner(agent=root_agent, app_name=app_name)
    session = await runner.session_service.create_session(
        app_name=app_name, user_id=user_id,
        state={"round_number": 0, "subject_prompt": SUBJECT_PROMPT, "painter_summary": "",
               "critic_feedback": experiment.latest_feedback, "accepted_score": 0, "rejection_streak": 0},
    )
    experiment.start_time = time.perf_counter()
    experiment.log("PAINTER-CRITIC V3 EXPERIMENT")
    experiment.log(SUBJECT_PROMPT)
    experiment.log(f"Available drawing tools: {len(drawing_tools)}")
    experiment.log(f"Maximum rounds: {MAX_ROUNDS}")
    message = types.Content(role="user", parts=[types.Part.from_text(text=SUBJECT_PROMPT)])

    # A single runner invocation: ADK's LoopAgent controls all rounds.
    # This iteration consumes events only; it does not orchestrate agents.
    async for event in runner.run_async(user_id=user_id, session_id=session.id, new_message=message):
        experiment.event_count += 1
        if event.content:
            for part in event.content.parts or []:
                if part.function_call:
                    experiment.log(f"\n[{event.author}] Tool call: {part.function_call.name}")
                    experiment.log(f"Arguments: {part.function_call.args}")
                elif part.function_response:
                    experiment.log(f"[{event.author}] Tool response: {part.function_response.response}")
                elif part.text and not getattr(part, "thought", False):
                    experiment.log(f"\n[{event.author}]\n{part.text}")
        if event.actions and event.actions.escalate:
            experiment.log(f"\n[{event.author}] Requested loop termination.")

    statistics = experiment.finalize()
    save_quality_plot(experiment)
    print("\n" + "=" * 65)
    print("FINAL EXPERIMENT RESULTS")
    print("=" * 65)
    print("Completed rounds:", statistics["completed_rounds"])
    print("Accepted candidates:", statistics["accepted_candidates"])
    print("Rejected candidates:", statistics["rejected_candidates"])
    print("Drawing attempts:", statistics["total_drawing_attempts"])
    print("Unique drawing tools used:", statistics["unique_tools_used"])
    print("Final retained score:", statistics["accepted_score"])
    print("Critic requested stop:", statistics["critic_requested_stop"])
    print("Termination reason:", statistics["termination_reason"])
    print("\nROUND-BY-ROUND EVALUATION")
    for review in experiment.reviews:
        decision = "ACCEPTED" if review["accepted"] else "REJECTED"
        print(f"Round {review['round']:03d} | Candidate: {review['candidate_score']}/10 | Retained: {review['retained_score']}/10 | {decision}")
    print("\nOutput directory:", experiment.output_dir.resolve())
    return statistics


if __name__ == "__main__":
    asyncio.run(main())
