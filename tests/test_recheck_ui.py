"""Smoke-test real Tk controls with the window hidden."""

import pytest

from mingjian.recheck_demo import open_example


def test_operator_can_resolve_or_defer_and_notice_stale_input(tmp_path):
    tk = pytest.importorskip("tkinter")
    from mingjian.recheck_ui import Workspace

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("No desktop display")
    root.withdraw()
    try:
        q = open_example(tmp_path)
        ui = Workspace(root, q)
        root.update_idletasks()
        assert ui.selected == 9 and len(ui.board.pending) == 4
        assert str(ui.confirm["state"]) == "disabled"
        ui.pick(3)
        ui.confirm.invoke()
        assert ui.board.items[8].target == 3 and ui.selected == 10
        ui.defer.invoke()
        assert ui.board.items[9].state == "deferred"
        ui.select(10)
        ui.undo.invoke()
        assert ui.board.items[9].state == "pending"
        q.act(q.read().version, 11, "confirm", 6)
        ui.pick(6)
        ui.confirm.invoke()
        assert "刷新" in ui.feedback.get() and ui.board.items[9].target is None
        ui.select(12)
        assert str(ui.confirm["state"]) == "disabled"
        ui.show_all.invoke()
        assert len(ui.visible()) == 12
        ui.select(9)
        ui.undo.invoke()
        assert ui.board.items[8].target is None
    finally:
        root.destroy()
