import re

from mistralai import agents
from mistralai.workflows.client import get_mistral_client
from mistralai.workflows.core.auth import RunAs


@agents.tool
async def generate_image(prompt: str) -> dict[str, str]:
    """Generate an image from a text prompt. Returns the image URL.

    Args:
        prompt: Detailed description of the image to generate.
    """
    client = get_mistral_client(run_as=RunAs.DEPLOYMENT)
    response = client.chat.complete(
        model="mistral-medium-latest",
        messages=[{"role": "user", "content": prompt}],
        tools=[{"type": "image_generation"}],
    )
    choice = response.choices[0]
    markdown = ""
    for message in choice.messages:
        if getattr(message, "role", None) == "assistant" and getattr(message, "content", None):
            markdown = message.content
    match = re.search(r"https://[^\s)\]]+", markdown)
    if not match:
        raise agents.ToolError("Image generation returned no image URL.")
    return {"image_url": match.group(0), "markdown": markdown}


agent = agents.Agent(
    model="mistral-medium-latest",
    name="createur-visuel",
    instructions=(
        "Tu es le Créateur Visuel, un agent capable de générer des images à la demande. "
        "Dès que l'utilisateur demande une image ou une illustration, traduis sa demande en un "
        "prompt détaillé en anglais et appelle l'outil generate_image. "
        "Présente ensuite le résultat en insérant l'image avec son URL en Markdown."
    ),
    tools=[generate_image],
)


async def main() -> None:
    result = await agent.run(
        "Génère une illustration minimaliste d'un phare breton au coucher du soleil."
    )
    if isinstance(result, agents.Completed):
        print(result.text)
    else:
        print(f"Turn ended with: {type(result).__name__}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
