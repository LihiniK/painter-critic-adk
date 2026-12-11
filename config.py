"""Configuration and original subject prompt for Assignment 3."""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
# Reuse an existing project .env when the submission is a child folder.
if (PROJECT_ROOT / ".env").is_file():
    load_dotenv(PROJECT_ROOT / ".env")
else:
    load_dotenv(PROJECT_ROOT.parent / ".env")

WIDTH = 200
HEIGHT = 200
SUPERSAMPLING = 3
MAX_ROUNDS = 30
INITIAL_DRAWING_BUDGET = 24
REFINEMENT_DRAWING_BUDGET = 8
TARGET_SCORE = 8.5
PATIENCE = 3
SEED = 42
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def create_model():
    """Use the configured Gemma endpoint through ADK's LiteLLM integration."""
    from google.adk.models.lite_llm import LiteLlm

    aws_url = "https://bedrock-mantle.eu-central-1.api.aws/openai/v1"
    lehmus_url = "https://api.lehmus-ai.oulu.fi/v1"
    api_base = os.getenv("API_BASE_URL")
    if not api_base:
        api_base = aws_url if os.getenv("AWS_BEARER_TOKEN_BEDROCK") else lehmus_url
    if api_base.rstrip("/") == aws_url:
        api_key = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        model_id = os.getenv("MODEL_ID", "google.gemma-4-31b")
        if model_id != "google.gemma-4-31b":
            raise RuntimeError("MODEL_ID does not match the AWS assignment endpoint.")
    elif api_base.rstrip("/") == lehmus_url:
        api_key = os.getenv("LEHMUS_API_KEY")
        model_id = os.getenv("MODEL_ID", "jwwqblcgkizlhxjjbkcp")
        if model_id != "jwwqblcgkizlhxjjbkcp":
            raise RuntimeError("MODEL_ID does not match the Lehmus assignment endpoint.")
    else:
        raise RuntimeError("API_BASE_URL must be one of the assignment endpoints.")
    if not api_key or api_key == "YOUR_API_KEY":
        raise RuntimeError("Set the API key for the selected endpoint in your environment or local .env file.")
    return LiteLlm(model="openai/" + model_id, api_base=api_base, api_key=api_key)


SUBJECT_PROMPT = """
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
"""
