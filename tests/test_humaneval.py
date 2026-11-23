from eb_sampler.humaneval import build_program, extract_code, run_check

PROBLEM = {
    "task_id": "Toy/0",
    "prompt": 'import math\n\n\ndef add(a, b):\n    """Add two numbers."""\n',
    "entry_point": "add",
    "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert math.isfinite(5)\n",
}


def test_extract_code_prefers_fenced_block():
    text = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert extract_code(text) == "def add(a, b):\n    return a + b\n"


def test_extract_code_unterminated_fence():
    assert extract_code("```python\nx = 1\n") == "x = 1\n"


def test_full_function_passes():
    text = "```python\ndef add(a, b):\n    return a + b\n```"
    assert run_check(build_program(PROBLEM, text)) == (True, "")


def test_body_only_passes():
    assert run_check(build_program(PROBLEM, "    return a + b\n"))[0]


def test_wrong_answer_fails():
    text = "```python\ndef add(a, b):\n    return a - b\n```"
    passed, err = run_check(build_program(PROBLEM, text))
    assert not passed and "AssertionError" in err


def test_infinite_loop_times_out():
    text = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    assert run_check(build_program(PROBLEM, text), timeout=1) == (False, "timeout")
