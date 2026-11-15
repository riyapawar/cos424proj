from peerinf.switch import answer_change, change_kind, parse_value


def test_parse_value():
    assert parse_value("9.70") == 9.7
    assert parse_value("1,234 people") == 1234.0
    assert parse_value("M50531") == 50531.0
    assert parse_value("New Hampshire") == "newhampshire"


def test_change_kind():
    assert change_kind("9.7", "9.70") == "same"
    assert change_kind("9.69", "9.7") == "rounding"
    assert change_kind("9.90", "9.91") == "numeric"
    assert change_kind("25", "0.25") == "scale"
    assert change_kind("Texas", "State of Texas") == "text-variant"
    assert change_kind("12", "Texas") == "mixed"


def test_answer_change_sets():
    assert answer_change(["77178", "66444"], ["66444", "77178"]) == "same"
    assert answer_change(["M50531", "F47206"], ["50531", "47206"]) == "same"
    assert answer_change(["1.32"], ["15231", "1.32", "1.25"]) == "subset"
    assert answer_change(["1.25"], ["1.32"]) == "numeric"
    assert answer_change(["1", "2"], ["3", "4"]) == "multi"
