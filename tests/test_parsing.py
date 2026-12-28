import pytest

from gabriel.utils.parsing import safe_json


def test_safe_json_with_comments():
    raw = (
        '[\n'
        '  {\n'
        '    "name": "Example",\n'
        '    "links": [\n'
        '      "https://example.com", // comment\n'
        '      "s3://bucket/file"  // another comment\n'
        '    ]\n'
        '  }\n'
        ']'
    )
    parsed = safe_json(raw)
    assert isinstance(parsed, list)
    assert parsed[0]["links"][0] == "https://example.com"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('{"text": "```json [7, 8] ```", "id": 1}', {"text": "```json [7, 8] ```", "id": 1}),
        ('["```{}```", 2]', ["```{}```", 2]),
        ('{/* note */ "text": "```[1]```"}', {"text": "```[1]```"}),
        ('Result:\n```json\n{"id": 1}\n```', {"id": 1}),
    ],
)
def test_safe_json_distinguishes_fences_from_string_content(raw, expected):
    assert safe_json(raw) == expected
