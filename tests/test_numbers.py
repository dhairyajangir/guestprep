import pytest

from guestprep.model import Section
from guestprep.pipeline import _check_numbers
from guestprep.verify import number_appears


@pytest.mark.parametrize(
    ("page", "quoted", "expected"),
    [
        ("The sample was 1,240 adults.", "1,240", True),
        ("The sample was 1240 adults.", "1,240", True),
        ("The sample was 1 240 adults.", "1240", True),
        ("The sample was 12400 adults.", "1,240", False),
        ("The sample was 12 adults.", "1,240", False),
        ("Only 420 people replied.", "42", False),
        ("Only 42 people replied.", "42", True),
        ("The rate was 12.5 percent.", "12.5%", True),
        ("The rate was 12.50 percent.", "12.5%", True),
        ("The rate was 12.4 percent.", "12.5%", False),
        ("Effects include 10 and then 22 cases.", "from 10 to 22", True),
        ("Effects include 10 cases.", "from 10 to 22", False),
        ("about half of readers", "about half", False),
        ("a drop of −3.2 points", "-3.2", True),
    ],
)
def test_number_appears_only_when_the_figure_is_on_the_page(page, quoted, expected):
    assert number_appears(page, quoted) is expected


def test_one_does_not_pass_on_a_chapter_label():
    assert number_appears("Chapter 1 introduces the method.", "1") is False
    assert number_appears("Figure 2 shows the curve.", "2") is False
    assert number_appears("See page 12 and Table 3.", "12") is False
    assert number_appears("Chapter 1 enrolled 40 adults.", "1") is False
    assert number_appears("Chapter 1 enrolled 40 adults.", "40") is True


def test_check_drops_a_number_cited_on_the_wrong_page():
    sections = {
        "1": "The trial enrolled 1,240 adults.",
        "2": "We cannot generalize beyond these clinics.",
    }
    items = [
        {"value": "1,240", "point": "adults enrolled", "ref": "1"},
        {"value": "1,240", "point": "cited on the wrong page", "ref": "2"},
        {"value": "99%", "point": "invented", "ref": "1"},
        {"value": "about half", "point": "not a figure", "ref": "1"},
    ]
    kept, flagged = _check_numbers(items, sections, "PDF")
    assert [(item.value, item.cite) for item in kept] == [("1,240", "p. 1")]
    assert [(item.value, item.reason) for item in flagged] == [
        ("1,240", "not on the cited page"),
        ("99%", "not on the cited page"),
        ("about half", "not on the cited page"),
    ]


def test_check_rejects_a_citation_that_is_not_a_page():
    kept, flagged = _check_numbers(
        [{"value": "1,240", "point": "adults", "ref": "appendix"}],
        {"1": "The trial enrolled 1,240 adults."},
        "PDF",
    )
    assert kept == []
    assert flagged[0].reason == "citation does not match a page"


def test_section_refs_are_not_rewritten_as_page_numbers():
    kept, flagged = _check_numbers(
        [{"value": "1,240", "point": "adults", "ref": "Methods"}],
        {"Methods": "The sample was 1,240 adults."},
        "EPUB",
    )
    assert [item.cite for item in kept] == ["Methods"]
    assert flagged == []
