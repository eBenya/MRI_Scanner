import base64
import json
import urllib.request


def call_llm_content(
    config: dict,
    model_name: str,
    system_prompt: str,
    content: list,
) -> str:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": config["temperature"],
        "max_tokens": config["max_tokens"],
    }
    request = urllib.request.Request(
        config["api_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=config["timeout_sec"]) as response:
        data = json.loads(response.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def call_llm(
    config: dict,
    model_name: str,
    system_prompt: str,
    user_text: str,
    image_path: str | None = None,
) -> str:
    content = [{"type": "text", "text": user_text}]
    if image_path:
        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            }
        )
    return call_llm_content(
        config,
        model_name,
        system_prompt,
        content,
    ).strip()
