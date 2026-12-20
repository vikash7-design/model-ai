import json
import logging
import threading

from config import MAX_NEW_TOKENS, MODEL_DIR, PROFILE_PATH


class ModelUnavailableError(RuntimeError):
    pass


_model = None
_tokenizer = None
_device = None
_model_lock = threading.Lock()


def _profile_answer(question, profile):
    question_lower = question.lower()

    field_questions = (
        ("name", ("name", "called")),
        ("location", ("location", "where", "live")),
        ("college", ("college", "studying")),
        ("degree", ("degree", "course")),
        ("department", ("department", "branch")),
        ("cgpa", ("cgpa", "grade")),
        ("skills", ("skill", "programming", "language")),
        ("projects", ("project", "developed")),
        ("interests", ("interest", "hobby")),
        ("achievements", ("achievement", "award")),
        ("career_goal", ("career", "goal", "future")),
    )

    for field, keywords in field_questions:
        if any(keyword in question_lower for keyword in keywords):
            value = profile.get(field)
            if isinstance(value, list):
                return ", ".join(value)
            if value is not None:
                return str(value)

    return "I don't have that information in my profile."


def _load_model():
    global _model, _tokenizer, _device

    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer, _device

    with _model_lock:
        if _model is not None and _tokenizer is not None:
            return _model, _tokenizer, _device

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except (ImportError, RuntimeError) as error:
            raise ModelUnavailableError(
                f"Model runtime could not start: {error}"
            ) from error

        _device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            model_options = {}

            if _device == "cuda":
                model_options.update(
                    {
                        "torch_dtype": torch.float16,
                        "device_map": "auto",
                    }
                )
            else:
                model_options["torch_dtype"] = torch.float32

            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_DIR,
                **model_options,
            )
            if _device == "cpu":
                _model.to(_device)
            else:
                _device = _model.get_input_embeddings().weight.device
            _model.eval()
        except OSError as error:
            raise ModelUnavailableError(
                f"Could not load the local model from {MODEL_DIR}."
            ) from error

    return _model, _tokenizer, _device


def generate_answer(question):
    with open(PROFILE_PATH, "r", encoding="utf-8") as file:
        profile = json.load(file)

    try:
        model, tokenizer, device = _load_model()
    except ModelUnavailableError as error:
        logging.warning("Using profile-only mode: %s", error)
        return _profile_answer(question, profile)

    personal_data = json.dumps(
        profile,
        indent=2,
        ensure_ascii=False,
    )

    system_prompt = f"""
You are a Personal AI Assistant.

Answer questions about the user using only the personal information below.

PERSONAL INFORMATION:

{personal_data}

INSTRUCTIONS:

1. Use only the supplied personal information.
2. Never invent personal facts.
3. If information is missing, say:
   I don't have that information in my profile.
4. Give direct and simple answers.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    import torch

    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    answer_tokens = outputs[0][input_ids.shape[1]:]
    answer = tokenizer.decode(
        answer_tokens,
        skip_special_tokens=True,
    )
    return answer.strip()
