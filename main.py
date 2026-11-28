from mistralai import agents
from mistralai.workflows.client import get_mistral_client
from mistralai.workflows.core.auth import RunAs


@agents.tool
async def generate_image(subject: str, size: str) -> dict[str, str]:
    """Generate an image of a subject at the requested size. Returns the image URL.

    Args:
        subject: What the image must show, described in detail.
        size: Image size or aspect ratio, e.g. "1024x1024", "1792x1024" or "portrait".
    """
    client = get_mistral_client(run_as=RunAs.DEPLOYMENT)
    response = client.chat.complete(
        model="mistral-medium-latest",
        messages=[
            {
                "role": "user",
                "content": (
                    f"Generate an image with this subject: {subject}. "
                    f"The image must have this size or aspect ratio: {size}."
                ),
            }
        ],
        tools=[{"type": "image_generation"}],
    )
    choice = response.choices[0]
    content = ""
    for message in choice.messages:
        if getattr(message, "role", None) == "assistant" and getattr(message, "content", None):
            content = message.content
    import re

    match = re.search(r"https://[^\s)\]]+", content)
    if not match:
        raise agents.ToolError("Image generation returned no image URL.")
    return {"image_url": match.group(0)}


agent = agents.Agent(
    model="mistral-medium-latest",
    name="createur-visuel",
    instructions=(
        "Tu es le Créateur Visuel, un agent capable de générer des images à la demande. "
        "Chaque demande doit préciser le sujet de l'image et sa taille (par exemple "
        "1024x1024, 1792x1024, portrait ou paysage). "
        "Si la taille est absente, demande-la à l'utilisateur avant de générer. "
        "Quand tu as le sujet et la taille, traduis le sujet en une description détaillée "
        "en anglais et appelle l'outil generate_image avec le sujet et la taille. "
        "Présente ensuite le résultat en insérant l'image avec son URL en Markdown."
    ),
    tools=[generate_image],
)


async def main() -> None:
    result = await agent.run(
        "Sujet : un phare breton au coucher du soleil. Taille : 1024x1024."
    )
    if isinstance(result, agents.Completed):
        print(result.text)
    else:
        print(f"Turn ended with: {type(result).__name__}")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
