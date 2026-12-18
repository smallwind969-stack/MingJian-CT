"""Local desktop view for the synthetic re-detection queue. No network or web server."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk

from .doctor_review import ReviewRevisionConflict
from .recheck_demo import ACTIONS, REASONS, STATES, open_example

BG, PANEL, NAVY, INK = "#eef3f8", "#ffffff", "#10263e", "#152d47"
FAINT, BLUE = "#556d84", "#1263c0"
FACE = "Microsoft YaHei UI"


def label(parent, text, size=10, color=INK, weight="normal", **kw):
    return tk.Label(
        parent,
        text=text,
        font=(FACE, size, weight),
        fg=color,
        bg=parent.cget("bg"),
        anchor="w",
        **kw,
    )


def button(parent, text, cmd, *, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=cmd,
        relief="flat",
        bd=0,
        font=(FACE, 10, "bold"),
        bg=BLUE if primary else "#e6eef7",
        fg="white" if primary else INK,
        activebackground="#b9daff",
        activeforeground=INK,
        disabledforeground="#9fb5cd",
        cursor="hand2",
        padx=13,
        pady=7,
    )


class Workspace:
    def __init__(self, root, queue):
        self.root, self.q, self.board = root, queue, queue.read()
        self.all_rows = tk.BooleanVar(root)
        self.feedback = tk.StringVar(
            root, "选择旧批注，再核对可关联的新候选。确认仅保存关联，不修改原始检测。"
        )
        root.title("明鉴智析 · 重检差异复核")
        root.configure(bg=BG)
        root.minsize(950, 660)
        root.geometry("1100x710")
        header = tk.Frame(root, bg=NAVY, padx=22, pady=13)
        header.pack(fill="x")
        label(header, "明鉴智析    /    重检差异复核", 15, "white", "bold").pack(side="left")
        label(header, "合成几何示例    ·    仅限同一序列", 10, "#afc8db").pack(side="right")
        bar = tk.Frame(root, bg=BG, padx=22, pady=12)
        bar.pack(fill="x")
        self.summary = label(bar, "", 11, INK, "bold")
        self.summary.pack(side="left")
        button(bar, "操作记录", self.audit).pack(side="right")
        button(bar, "刷新", self.refresh).pack(side="right", padx=8)
        tk.Label(
            root,
            textvariable=self.feedback,
            anchor="w",
            font=(FACE, 10),
            fg=NAVY,
            bg=BG,
            padx=22,
            pady=12,
        ).pack(side="bottom", fill="x")

        main = tk.Frame(root, bg=BG, padx=22)
        main.pack(fill="both", expand=True)
        left = tk.Frame(main, bg=PANEL, padx=14, pady=12)
        left.pack(side="left", fill="y", padx=(0, 14))
        top = tk.Frame(left, bg=PANEL)
        top.pack(fill="x", pady=(0, 10))
        label(top, "原批注", 12, INK, "bold").pack(side="left")
        self.show_all = tk.Checkbutton(
            top,
            text="显示全部",
            bg=PANEL,
            fg=FAINT,
            variable=self.all_rows,
            command=self.redraw,
            activebackground=PANEL,
            font=(FACE, 10),
        )
        self.show_all.pack(side="right")
        self.listbox = tk.Listbox(
            left,
            width=34,
            height=12,
            font=(FACE, 11),
            relief="flat",
            selectbackground="#daeaff",
            selectforeground="#064a96",
            activestyle="none",
            fg=INK,
            bg=PANEL,
            borderwidth=0,
            highlightthickness=0,
            exportselection=False,
        )
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)
        guide = tk.Frame(left, bg="#eff5fb", padx=12, pady=9)
        guide.pack(fill="x")
        label(guide, "核对规则", 10, INK, "bold").pack(anchor="w")
        for text in (
            "蓝点代表候选，橙色十字代表原批注。",
            "一个候选至多关联一条旧批注。",
            "暂缓的批注仍留在待核对列表。",
        ):
            label(guide, text, 9, FAINT).pack(anchor="w", pady=(3, 0))

        detail = tk.Frame(main, bg=PANEL, padx=18, pady=14)
        detail.pack(fill="both", expand=True)
        self.title = label(detail, "", 13, INK, "bold")
        self.title.pack(fill="x")
        self.note = label(detail, "", 10, FAINT)
        self.note.pack(fill="x", pady=(6, 12))
        foot = tk.Frame(detail, bg=PANEL)
        foot.pack(side="bottom", fill="x", pady=(12, 0))
        self.confirm = button(foot, "确认关联", lambda: self.act("confirm"), primary=True)
        self.confirm.pack(side="right")
        self.defer = button(foot, "暂缓", lambda: self.act("defer"))
        self.defer.pack(side="right", padx=10)
        self.undo = button(foot, "撤销人工决定", lambda: self.act("undo"))
        self.undo.pack(side="left")
        self.choices = tk.Frame(detail, bg=PANEL)
        self.choices.pack(side="bottom", fill="x")
        self.graph = tk.Canvas(detail, bg=NAVY, bd=0, highlightthickness=0, width=490, height=192)
        self.graph.pack(fill="both", expand=True)
        self.graph.bind("<Configure>", lambda _: self.draw())
        self.selected, self.target = None, None
        self.redraw()

    def visible(self):
        return self.board.items if self.all_rows.get() else self.board.pending

    def redraw(self):
        self.summary.configure(
            text=(
                f"原批注 {len(self.board.items)}      自动保留 "
                f"{sum(i.state == 'automatic' for i in self.board.items)}      "
                f"人工确认 {sum(i.state == 'confirmed' for i in self.board.items)}      "
                f"待核对 {len(self.board.pending)}（含暂缓）"
            )
        )
        self.listbox.delete(0, "end")
        for row in self.visible():
            self.listbox.insert(
                "end", f"  {row.number:02}    {REASONS[row.reason]}    ·    {STATES[row.state]}"
            )
        numbers = [row.number for row in self.visible()]
        if self.selected not in numbers:
            self.selected = numbers[0] if numbers else None
        self.select(self.selected)

    def on_select(self, _event):
        idx = self.listbox.curselection()
        if idx:
            self.select(self.visible()[idx[0]].number)

    def select(self, number):
        self.selected, self.target = number, None
        if number is not None:
            index = [i.number for i in self.visible()].index(number)
            self.listbox.selection_clear(0, "end")
            self.listbox.selection_set(index)
            self.listbox.see(index)
        self.details()

    def pick(self, number):
        self.target = number
        self.details()

    def details(self):
        for child in self.choices.winfo_children():
            child.destroy()
        self.confirm.config(state="disabled")
        self.defer.config(state="disabled")
        self.undo.config(state="disabled")
        if self.selected is None:
            self.title.config(text="本轮没有待处理的旧批注")
            self.note.config(text="可勾选「显示全部」回看关联。")
            self.draw()
            return

        item = self.board.items[self.selected - 1]
        self.title.config(
            text=f"批注 {item.number:02}    /    {REASONS[item.reason]}    ·    {STATES[item.state]}"
        )
        self.note.config(
            text=(
                f'上次修正位置 {item.note["world_xyz_mm"]} mm    '
                f'直径 {item.note["diameter_mm"]} mm    坐标按 X、Y、Z 排列'
            )
        )
        if not item.options:
            label(self.choices, "未找到共享定位点。保留原批注，等待人工复查。", color=FAINT).pack(
                pady=10
            )
        for idx in item.options:
            other = next((i for i in self.board.items if i.target == idx), None)
            row = self.board.candidates[idx - 1]
            text = f'候选 {idx:02}     {row["world_xyz_mm"]} mm'
            if other:
                text += f"     已关联批注 {other.number:02}"
            option = button(
                self.choices,
                text,
                lambda n=idx: self.pick(n),
                primary=self.target == idx or item.target == idx,
            )
            option.config(
                anchor="w", pady=5, state="disabled" if other or item.target else "normal"
            )
            option.pack(fill="x", pady=(6, 0))
        if item.target is None and self.target in item.options:
            self.confirm.config(state="normal")
        if item.state != "deferred":
            self.defer.config(state="normal")
        if item.state in ("confirmed", "deferred"):
            self.undo.config(state="normal")
        self.draw()

    def draw(self):
        g = self.graph
        g.delete("all")
        if self.selected is None:
            return
        item = self.board.items[self.selected - 1]
        width, height = g.winfo_width(), g.winfo_height()
        x, y, _ = item.note["world_xyz_mm"]
        zoom = min(width / 24, height / 10)
        cx, cy = width / 2, height / 2
        for i in range(-12, 13):
            g.create_line(cx + i * zoom, 0, cx + i * zoom, height, fill="#1a354f")
            g.create_line(0, cy + i * zoom, width, cy + i * zoom, fill="#1a354f")
        for idx in item.options:
            a, b, _ = self.board.candidates[idx - 1]["world_xyz_mm"]
            px, py = cx + (a - x) * zoom, cy + (b - y) * zoom
            selected = idx in (self.target, item.target)
            color = "#63e5c4" if selected else "#82c4ff"
            g.create_line(cx, cy, px, py, fill=color, width=2, dash=(4, 3))
            g.create_oval(px - 6, py - 6, px + 6, py + 6, fill=color, outline=NAVY)
            g.create_text(px, py - 29, text=f"候选 {idx:02}", fill=color, font=(FACE, 10, "bold"))
        g.create_line(cx - 9, cy, cx + 9, cy, width=3, fill="#ffbc77")
        g.create_line(cx, cy - 9, cx, cy + 9, width=3, fill="#ffbc77")
        g.create_text(cx, cy + 25, text="原批注", fill="#ffbc77", font=(FACE, 10, "bold"))
        g.create_text(
            12,
            height - 14,
            text="XY 投影    ·    每格 1 mm    ·    层间差异见下方 Z 坐标",
            fill="#b5cbe1",
            anchor="w",
            font=(FACE, 9),
        )

    def refresh(self):
        self.board = self.q.read()
        self.redraw()

    def act(self, action):
        try:
            self.board = self.q.act(
                self.board.version,
                self.selected,
                action,
                self.target if action == "confirm" else None,
            )
            self.feedback.set(
                f"已保存批注 {self.selected:02} 的操作「{ACTIONS[action]}」。原始信息保留。"
            )
            self.redraw()
        except (ReviewRevisionConflict, ValueError) as e:
            self.refresh()
            self.feedback.set(f"{e} 已刷新当前列表。")

    def audit(self):
        log = tk.Toplevel(self.root)
        log.title("当前检测与批注版本的操作记录")
        panel = tk.Listbox(log, width=76, height=14, font=(FACE, 11), bg=PANEL, fg=INK)
        panel.pack(fill="both", expand=True)
        for e in reversed(self.board.history):
            panel.insert(
                "end",
                f'   {e["created_utc"]} UTC      批注 {e["item"]:02}    '
                f'{ACTIONS[e["action"]]}    候选 {e["target"] or "—"}',
            )
        if not self.board.history:
            panel.insert("end", "当前版本尚无人工操作。")


def main():
    parser = argparse.ArgumentParser(description="明鉴智析 · 合成差异复核台")
    parser.add_argument("--store", type=Path, help="保留演示操作的独立目录")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = tk.Tk()
        Workspace(root, open_example(args.store or tmp))
        root.mainloop()


if __name__ == "__main__":
    main()
