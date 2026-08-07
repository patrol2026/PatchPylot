import ast
import re
import textwrap


def sanitize_code(input_string, split_word, target_name=None):
    opening, closing = split_word
    fenced_blocks = re.findall(
        r"```(?:python|py|plaintext|text)?[ \t]*\r?\n?(.*?)```",
        input_string,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced_blocks:
        # Prefer a block containing an accidentally repeated top-level
        # declaration. Otherwise use the first non-empty block, matching the
        # single-block output contract while tolerating extra model prose.
        declaration_block = next(
            (
                block
                for block in fenced_blocks
                if _contains_target_function(block, target_name)
            ),
            None,
        )
        input_string = declaration_block or next(
            (block for block in fenced_blocks if block.strip()),
            fenced_blocks[0],
        )
    else:
        begin = input_string.find(opening)
        if begin != -1:
            begin += len(opening)
            end = input_string.find(closing, begin)
            input_string = (
                input_string[begin:] if end == -1 else input_string[begin:end]
            )

    # Models occasionally return a bare closing fence or use another language
    # label. Remove any remaining Markdown fence so it cannot reach the Python
    # evaluator as source code.
    input_string = re.sub(r"```(?:python|py|plaintext|text)?", "", input_string)
    input_string = _extract_full_function_body(input_string, target_name)
    code_1 = []
    for i in input_string.split("\n"):
        if i[:7] != "assert " and i[:1] != "#":
            code_1.append(i)
    output_string = "\n".join(code_1)

    return output_string


def _extract_full_function_body(
    input_string: str,
    target_name: str | None = None,
) -> str:
    """Convert an accidental full-function response into a function body.

    The repair contract asks for an indented body, but small local models
    sometimes repeat the declaration inside the code fence.  Only treat a
    declaration at column zero as accidental; an indented ``def`` may be a
    legitimate nested function in the requested body.
    """
    source = textwrap.dedent(input_string).strip("\n")
    if not source:
        return input_string
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return input_string

    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and (target_name is None or node.name == target_name)
        ),
        None,
    )
    if function is None or not function.body:
        return input_string

    # The AST line offsets let us remove exactly the declaration and retain
    # decorators-free function-body source, including nested definitions.
    lines = source.splitlines()
    body_start = function.body[0].lineno - 1
    body_end = function.end_lineno or len(lines)
    return "\n".join(lines[body_start:body_end])


def _contains_target_function(source: str, target_name: str | None) -> bool:
    """Return whether a fenced block contains the expected top-level function."""
    try:
        tree = ast.parse(textwrap.dedent(source).strip("\n"))
    except SyntaxError:
        return bool(
            re.search(r"^def\s+[A-Za-z_]\w*\s*\(", source, re.MULTILINE)
        )
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (target_name is None or node.name == target_name)
        for node in tree.body
    )


def remove_code_blocks(input_text):
    code_block_pattern = r"```python[\s\S]*?```"
    cleaned_text = re.sub(code_block_pattern, "", input_text)

    return cleaned_text


def get_content(input_string, split_word):
    if input_string.find(split_word[0]) != -1:
        begin = input_string.find(split_word[0])
        if input_string.rfind(split_word[1]) != -1:
            end = input_string.rfind(split_word[1])
            if begin == end:
                output_string = input_string[begin + len(split_word[0]) :]
            else:
                output_string = input_string[begin + len(split_word[0]) : end]
            return output_string

    while input_string.find("```python") != -1:
        start = input_string.find("```python")
        end = input_string.find("```", start + 1)
        if end != -1:
            input_string = input_string[:start] + input_string[end + 1 :]
        else:
            input_string = input_string[:start]
    input_string = input_string.replace("```python", "")
    input_string = input_string.replace("```plaintext", "")
    input_string = input_string.replace("```text", "")
    input_string = input_string.replace("```", "")
    return input_string


def remove_unindented_lines(code, ok_starts):
    new_code = ""
    for line in code.splitlines():
        if any([line.startswith(t) for t in ok_starts]) or line.strip() == "":
            new_code += line + "\n"
            continue

        lspace = len(line) - len(line.lstrip())
        if lspace == 0:
            continue

        new_code += line + "\n"

    return new_code


def to_four_space_indents(old_code):
    new_code = ""
    for line in old_code.splitlines():
        lspace = len(line) - len(line.lstrip())
        if lspace == 3:
            new_code += " "
        new_code += line + "\n"
    return new_code
