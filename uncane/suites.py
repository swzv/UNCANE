"""Original deterministic cases and optional EvalPlus prediction collection."""
import ast
from dataclasses import dataclass
import json
import random
import struct
import zlib

from .backend import Completion, image_part
from .runtime import UnsupportedOperation

SUITE_REVISION = "uncane-original-1"
TOOL = {"type": "function", "function": {"name": "lookup_station",
        "description": "Look up a train station by its code",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                       "required": ["code"], "additionalProperties": False}}}


@dataclass(frozen=True)
class Case:
    id: str
    suite: str
    messages: list[dict]
    expected: object
    validator: str = "exact"
    depth: int | None = None


def ask(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]


def make_cases(names: list[str], count: int, seed: int) -> list[Case]:
    if not 1 <= count <= 500:
        raise ValueError("Choose 1–500 cases per suite")
    rng = random.Random(seed)
    cases = []
    for suite in dict.fromkeys(names):
        if suite not in {"math", "reasoning", "instruction", "json", "tool", "context", "vision"}:
            raise ValueError(f"Unknown built-in suite: {suite}")
        for i in range(count):
            a, b, c = (rng.randrange(2, 40) for _ in range(3))
            key = f"{suite}-{i:04}"
            code = f"ST{rng.randrange(1000, 9999)}"
            if suite == "math":
                cases.append(Case(key, suite, ask(f"Output only the integer ({a} * {b}) - {c}."), str(a*b-c)))
            elif suite == "reasoning":
                prompt = f"Bin A has {a} items. Bin B has {b} more than A. You move {c} new items from storage to B. Output only the total in A and B."
                cases.append(Case(key, suite, ask(prompt), str(2*a+b+c)))
            elif suite == "instruction":
                cases.append(Case(key, suite, ask(f"Output {code} on line 1 and {code.lower()} on line 2. No other text."),
                                  f"{code}\n{code.lower()}"))
            elif suite == "json":
                prompt = f"Return only JSON object with exactly three keys: code string {code}, count integer {a}, and active boolean true."
                cases.append(Case(key, suite, ask(prompt), {"code": code, "count": a, "active": True}, "json"))
            elif suite == "tool":
                cases.append(Case(key, suite, ask(f"Call lookup_station with the code {code}."),
                                  {"code": code}, "tool"))
            elif suite == "context":
                for depth in (5, 25, 50, 75, 95):
                    variant = i % 4
                    second = f"ST{a:02}{b:02}"
                    expected = [code, second] if variant == 1 else str(a + b) if variant == 2 else code
                    fact = (f"\nReference station: {code}. Backup station: {second}. "
                            f"Delivery count: {a}. Reserve count: {b}.\n")
                    question = ("Return a JSON array containing reference and backup station codes in that order."
                                if variant == 1 else "Return only the delivery plus reserve count."
                                if variant == 2 else "Return only the reference station code.")
                    cases.append(Case(f"{key}-{depth}", suite,
                                      ask(f"Archive follows.\n{{LEFT}}{fact}{{RIGHT}}\n{question}"),
                                      expected, "json" if variant == 1 else "multiturn" if variant == 3 else "exact",
                                      depth))
            else:
                examples = [
                    ([a % 10, b % 10, c % 10], "Read the three digits, left to right. Output only the digits.",
                     f"{a%10}{b%10}{c%10}"),
                    ([a % 10, b % 10], "A record shows two values. Output only the value in the second row.", str(b%10)),
                    ([a % 8 + 1, b % 8 + 1], "Which bar is taller? Output only LEFT, RIGHT, or EQUAL.",
                     "LEFT" if a%8 > b%8 else "RIGHT" if a%8 < b%8 else "EQUAL"),
                    ([a % 10, b % 10], "Output only the sum of the two depicted digits.", str(a%10+b%10)),
                ]
                index = i % len(examples)
                values, prompt, answer = examples[index]
                img = vision_png(values, index)
                messages = [{"role": "user", "content": [{"type": "text", "text": prompt}, image_part(img)]}]
                cases.append(Case(key, suite, messages, answer))
    return cases


def context_messages(case: Case, count_tokens, target: int) -> list[dict]:
    if case.depth is None:
        return case.messages
    pattern = case.messages[0]["content"]
    # Fixed distractors, actual tokenizer calibration, and a deterministic fact depth.
    filler = [
        f"Archive shelf {n:05d} contains sample ZX{(n * 7919) % 100000:05d} and a neutral field note.\n"
        for n in range(target)
    ]

    def messages(n: int):
        split = n * case.depth // 100
        content = pattern.replace("{LEFT}", "".join(filler[:split])).replace("{RIGHT}", "".join(filler[split:n]))
        if case.validator == "multiturn":
            archive, question = content.rsplit("\n", 1)
            return [*ask(archive), {"role": "assistant", "content": "Archive received."}, *ask(question)]
        return ask(content)

    low, high = 0, target
    for _ in range(24):
        if low + 1 >= high:
            break
        middle = (low + high) // 2
        if count_tokens(messages(middle)) <= target:
            low = middle
        else:
            high = middle
    return messages(low)


def parse_json(text: str):
    def unique(pairs):
        output = {}
        for key, value in pairs:
            if key in output:
                raise ValueError("Duplicate JSON key")
            output[key] = value
        return output

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)


def strict_equal(a, b) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def score(case: Case, completion: Completion) -> tuple[str, bool | None]:
    if completion.finish_reason == "length":
        return "truncated", False
    text = completion.text.strip()
    try:
        if case.validator == "syntax":
            ast.parse(strip_code(text))
            return "unmeasured", None
        if case.validator == "json":
            actual = parse_json(text)
        elif case.validator == "tool":
            calls = completion.tool_calls
            if len(calls) != 1 or calls[0]["name"] != TOOL["function"]["name"]:
                return "invalid", False
            actual = parse_json(calls[0]["arguments"])
        else:
            actual = text
    except (ValueError, SyntaxError, KeyError):
        return ("unmeasured_invalid_syntax", None) if case.validator == "syntax" else ("invalid", False)
    return "ok", strict_equal(actual, case.expected)


def strip_code(text: str) -> str:
    lines = text.strip().splitlines()
    if len(lines) >= 2 and lines[0] in {"\x60\x60\x60python", "\x60\x60\x60"} and lines[-1] == "\x60\x60\x60":
        return "\n".join(lines[1:-1])
    return text


def evalplus_cases(suite: str, count: int) -> list[Case]:
    if suite not in {"humaneval", "mbpp"}:
        raise ValueError("Choose humaneval or mbpp")
    try:
        import importlib.metadata
        if importlib.metadata.version("evalplus") != "0.3.1":
            raise UnsupportedOperation("EvalPlus 0.3.1 is required for dataset revision parity")
        from evalplus.data import get_human_eval_plus, get_mbpp_plus
    except ImportError as e:
        raise UnsupportedOperation("Install pinned EvalPlus in the user-run environment") from e
    except importlib.metadata.PackageNotFoundError as e:
        raise UnsupportedOperation("Install pinned EvalPlus in the user-run environment") from e
    problems = (get_human_eval_plus if suite == "humaneval" else get_mbpp_plus)()
    return [Case(key, suite, ask("Return a complete Python solution only.\n\n" + data["prompt"]),
                 None, "syntax") for key, data in list(problems.items())[:count]]


DIGITS = ("111101101101111", "010110010010111", "111001111100111", "111001111001111",
          "101101111001001", "111100111001111", "111100111101111", "111001010010010",
          "111101111101111", "111101111001111")


def vision_png(values: list[int], variant: int) -> bytes:
    width, height = 128, 80
    rows = [bytearray([255] * width) for _ in range(height)]

    def rectangle(x, y, w, h, shade=25):
        for row in rows[y:y+h]:
            row[x:x+w] = bytes([shade]) * w

    def digit(x, y, value):
        for i, bit in enumerate(DIGITS[value]):
            if bit == "1":
                rectangle(x + i%3*5, y + i//3*5, 5, 5)

    if variant == 2:
        for i, value in enumerate(values):
            rectangle(24 + i*52, 68 - value*7, 24, value*7)
        rectangle(12, 68, 104, 2)
    elif variant == 1:
        for i, value in enumerate(values):
            y = 8 + i*35
            rectangle(24, y, 80, 1)
            digit(56, y+5, value)
    else:
        for i, value in enumerate(values):
            digit(25 + i*28, 28, value)

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload +
                struct.pack(">I", zlib.crc32(kind + payload)))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row for row in rows))) + chunk(b"IEND", b""))
