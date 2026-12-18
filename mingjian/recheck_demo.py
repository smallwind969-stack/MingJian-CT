"""Repeatable offline annotation-reconciliation example, using synthetic geometry only."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .ai_snapshot import load_ai_snapshot, save_ai_snapshot
from .doctor_review import (
    ReviewRevisionConflict,
    assign_stable_ids,
    candidate_key,
    load_review,
    save_review,
    snapshot_findings,
)
from .recheck import Queue


REASONS = {
    "same": "原位置",
    "member": "代表层变化",
    "merge": "多个批注共用候选",
    "split": "候选拆分",
    "missing": "未找到对应位置",
    "ambiguous": "关联不确定",
}
STATES = {"automatic": "唯一匹配", "pending": "待核对", "confirmed": "人工确认", "deferred": "暂缓"}
ACTIONS = {"confirm": "确认", "undo": "撤销", "defer": "暂缓"}


def _anchor(i, dx=0, dz=0):
    x, y = (i - 1) % 4, (i - 1) // 4
    return dict(
        world_xyz_mm=[12 + 10 * x + dx, 10 + 10 * y, 4 + dz], box_size_mm=[6, 7], score=0.75
    )


def example():
    """Expected note numbers are assigned by construction, before running the matcher."""
    notes = []
    for i in range(1, 13):
        notes.append(
            dict(
                nodule_id=f"A{i:02d}",
                candidate_key=candidate_key(_anchor(i)),
                source="model",
                physician_edited=True,
                geometry_edited=True,
                diameter_mm=round(4 + i / 10, 1),
                world_xyz_mm=_anchor(i, 1)["world_xyz_mm"],
            )
        )

    def shifted(i):
        return dict(_anchor(i, dz=1), presence_members=[_anchor(i)])

    def part(dx):
        return dict(_anchor(9, dx), presence_members=[_anchor(9)])

    joined = dict(_anchor(10, 5), presence_members=[_anchor(10), _anchor(11)])
    # An uncoupled new candidate replaces the missing twelfth note in the list.
    # The left column is the expected old note number, never matcher input.
    ordered = [
        (3, _anchor(3)),
        (7, shifted(7)),
        (None, part(-2)),
        (2, _anchor(2)),
        (8, shifted(8)),
        (None, joined),
        (None, part(2)),
        (4, _anchor(4)),
        (5, shifted(5)),
        (None, _anchor(13)),
        (6, shifted(6)),
        (1, _anchor(1)),
    ]
    return notes, ordered


def open_example(base, rotation=0):
    """Initialize a dedicated demonstration once. Reopening keeps operator actions."""
    study = f"synthetic-recheck-{rotation}"
    queue = Queue(base, study)
    if load_review(base, study)["revision"]:
        if load_ai_snapshot(base, study)["detection_revision"] != "generated-2":
            raise ValueError("示例目录已存在其他状态，请改用新的空目录。")
        return queue
    notes, ordered = example()
    rotated = ordered[rotation:] + ordered[:rotation]
    save_review(base, study, findings=notes, expected_review_revision=0)
    keyed = assign_stable_ids([row for _, row in rotated], notes)
    save_ai_snapshot(base, study, "generated-2", snapshot_findings(keyed))
    return queue


def benchmark(base):
    """Evaluate all rotations of one fixture. Do not count rotations as new scans."""
    notes, ordered = example()
    for rotation in range(len(ordered)):
        q = open_example(base, rotation)
        board = q.read()
        expected = [n for n, _ in ordered[rotation:] + ordered[:rotation]]
        projected = board.merged()
        errors = sum(
            item.target is not None and expected[item.target - 1] != item.number
            for item in board.items
        )
        for source, row in zip(expected, projected["model_findings"]):
            diameter = notes[source - 1]["diameter_mm"] if source else None
            if row.get("diameter_mm") != diameter:
                raise AssertionError("Unexpected assignment in projected view")
        unlinked = [r["nodule_id"] for r in projected["unmatched_physician_reviews"]]
        if unlinked != [n["nodule_id"] for n in notes[8:]] or errors:
            raise AssertionError("Unexpected note loss or transfer")
        if rotation == 0:
            initial = board
            original_queue = q
            initial_errors = errors
    # A scripted operator choice illustrates persistence, not medical ground truth.
    changed = original_queue.act(initial.version, 9, "confirm", 3)
    original_queue.act(changed.version, 12, "defer")
    after = open_example(base).read()
    return {
        "baseline_reviews": len(notes),
        "new_candidates": len(ordered),
        "automatic_links": sum(i.state == "automatic" for i in initial.items),
        "wrong_automatic_links": initial_errors,
        "unresolved_notes": len(initial.pending),
        "reasons": dict(Counter(i.reason for i in initial.items)),
        "reordered_inputs_checked": len(ordered),
        "after_manual": {
            "confirmed": sum(i.state == "confirmed" for i in after.items),
            "remaining": len(after.pending),
            "deferred": sum(i.state == "deferred" for i in after.items),
        },
    }


def interactive(q):
    """Text fallback for machines with no GUI. Numbers refer to the displayed snapshot."""
    print("明鉴智析  /  重检差异复核 · 合成示例")
    print("confirm 9 3 确认配对    defer 12 暂缓    undo 9 撤销人工决定")
    print("all 全部批注    log 操作记录    quit 退出")
    show_all = False
    while True:
        board = q.read()
        print(f"待核对 {len(board.pending)} / {len(board.items)} 条（含暂缓）")
        for item in board.items if show_all else board.pending:
            note = item.note
            options = (
                "  ".join(
                    f'#{idx} {board.candidates[idx-1]["world_xyz_mm"]}' for idx in item.options
                )
                or "无"
            )
            print(
                f'{item.number:02}  {note["world_xyz_mm"]}  {note["diameter_mm"]} mm  '
                f'{REASONS[item.reason]}  {STATES[item.state]}  {options}  已选 {item.target or "—"}'
            )
        show_all = False
        try:
            args = input("> ").strip().split()
            if not args:
                continue
            if args == ["quit"]:
                return
            if args == ["all"]:
                show_all = True
            elif args == ["log"]:
                for e in board.history:
                    print(e["created_utc"], e["item"], ACTIONS[e["action"]], e["target"] or "—")
            elif len(args) in (2, 3):
                q.act(
                    board.version, int(args[1]), args[0], int(args[2]) if len(args) == 3 else None
                )
            else:
                print("请使用列出的命令。")
        except EOFError:
            return
        except (ReviewRevisionConflict, ValueError) as exc:
            print(exc)


def main(argv=None):
    parser = argparse.ArgumentParser(description="明鉴智析 · 合成重检演示")
    parser.add_argument("--cli", action="store_true", help="交互命令行")
    parser.add_argument("--store", type=Path, help="保留演示操作的独立目录")
    args = parser.parse_args(argv)
    with TemporaryDirectory() as tmp:
        if args.cli:
            interactive(open_example(args.store or tmp))
        elif args.store:
            parser.error("--store 仅可用于交互模式")
        else:
            print(json.dumps(benchmark(tmp), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
