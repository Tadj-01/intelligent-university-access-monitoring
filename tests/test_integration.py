from integration.registry import get_modules

def test_all_15_modules_are_registered():
    modules = get_modules()
    assert len(modules) == 15
    assert "SP14" in modules
    assert "SP15" in modules

test_all_15_modules_are_registered()