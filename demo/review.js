"use strict";

const byId = id => document.getElementById(id);
const colors = {A: "#6ae0de", B: "#ffb970"};
const frame = byId("frame"), strip = byId("strip"), chart = byId("chart");
const pad = i => String(i + 1).padStart(2, "0");
let tracks = demoTracks(), selected = "A", current = 3;
const count = tracks[0].slice_boxes.length;
const chosen = () => tracks.find(item => item.nodule_id === selected);
const geometry = i => reviewGeometry(tracks, i, selected);

function grid() {
    let axes = "";
    for (let i = 0; i < 6; i++) {
        axes += `<text x="${50+100*i}" y="316" text-anchor="middle">${10*i}</text>`;
    }
    for (let i = 0; i < 5; i++) {
        axes += `<text x="38" y="${56+60*i}" text-anchor="end">${6*i}</text>`;
    }
    return `<defs>
        <pattern id="fine" width="10" height="10" patternUnits="userSpaceOnUse">
            <path d="M0 10V0H10" fill="none" stroke="#152d44" stroke-width=".7"/>
        </pattern>
        <pattern id="major" width="50" height="50" patternUnits="userSpaceOnUse">
            <rect width="50" height="50" fill="url(#fine)"/>
            <path d="M0 50V0H50" fill="none" stroke="#28425c" stroke-width="1.1"/>
        </pattern>
    </defs>
    <rect x="50" y="50" width="500" height="240" stroke="#37526d" fill="url(#major)"/>
    <g fill="#86a3c1" font-size="10">
        ${axes}<text x="50" y="28">Y / mm</text><text x="524" y="338">X / mm</text>
        <text x="550" y="28" text-anchor="end">Z = ${current.toFixed(1)} mm</text>
    </g>`;
}

function drawing(i, mini) {
    const view = geometry(i);
    return view.visibleFindingsOnSlice().map(f => {
        const id = f.nodule_id, color = colors[id], active = selected === id;
        const box = view.displayedBoxOnSlice(f);
        const x = box.x1, y = box.y1, w = box.x2-x, h = box.y2-y;
        const {bbox_xyxy: [x1, y1, x2, y2]} = f.slice_boxes[i];
        const mx = (x1+x2)/2, my = (y1+y2)/2;
        if (mini) {
            return `<circle cx="${mx}" cy="${my}" r="14" fill="${color}"/>
                    <rect x="${x}" y="${y}" width="${w}" height="${h}" stroke="${color}"
                        stroke-width="6" fill="${color}" fill-opacity=".12"/>`;
        }
        const contours = [0.42, 0.32, 0.22].map((r,k) =>
            `<ellipse rx="${(x2-x1)*r}" ry="${(y2-y1)*r*.86}" stroke-opacity="${0.32+k*.15}"
                fill-opacity=".045" stroke-width="1"/>`).join("");
        const previous = f.geometry_edited ?
            `<rect x="${x1}" y="${y1}" width="${x2-x1}" height="${y2-y1}"
                stroke="#c1d4e8" stroke-dasharray="4 4" fill="none"/>` : "";
        const guide = active ? `<path d="M50 ${y+h/2}H550M${x+w/2} 50V290"
            stroke="${color}" stroke-dasharray="2 5" stroke-opacity=".34"/>` : "";
        const label = active ? " · 选中" : "";
        return `<g>
            ${guide}
            <g transform="translate(${mx} ${my}) rotate(${id==="A"?-28:31})" fill="${color}" stroke="${color}">
                ${contours}<circle r="3"/>
            </g>
            ${previous}
            <rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${color}"
                fill-opacity="${active ? .09 : .025}" stroke="${color}" stroke-width="${active?1.8:1}"/>
            <rect x="${x-1}" y="${y-21}" width="${active?67:22}" height="21" rx="2" fill="${color}"/>
            <text x="${x+6}" y="${y-6}" fill="#061726" font-weight="bold" font-size="12">${id}${label}</text>
        </g>`;
    }).join("");
}

function trend() {
    const chartX = i => 16 + i*43.5;
    const chartY = s => 9 + (1-s)*145;
    const scores = tracks.map(f => {
        const pts = f.slice_boxes.map(({score},i) => [chartX(i),chartY(score)]);
        const color = colors[f.nodule_id];
        const dots = pts.map(([x,y],i) =>
            `<circle cx="${x}" cy="${y}" fill="${color}" r="${i===current?4.5:2.6}"/>`).join("");
        return `<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>${dots}`;
    }).join("");
    const labels = tracks[0].slice_boxes.map((_,i) =>
        `<text x="${chartX(i)}" y="109" text-anchor="middle" font-size="12" fill="${current===i?"white":"#8fa9bf"}">${pad(i)}</text>`).join("");
    chart.innerHTML = `<path d="M16 18H277M16 51H277M16 84H277" stroke="#2a435c"/>
        <path d="M${chartX(current)} 8V91" stroke="#94b6d9" stroke-dasharray="3 3"/>${labels}${scores}`;
}

function render() {
    byId("slice").textContent = pad(current) + " / " + pad(count-1);
    frame.innerHTML = grid() + drawing(current, false);
    for (const button of strip.querySelectorAll(".thumb")) {
        const i = Number(button.dataset.index);
        button.setAttribute("aria-current", String(i === current));
        button.querySelector("svg").innerHTML = drawing(i,true);
    }
    byId("prev").disabled = current === 0;
    byId("next").disabled = current === count-1;
    for (const f of tracks) {
        const btn = byId("pick" + f.nodule_id);
        btn.setAttribute("aria-pressed", String(selected === f.nodule_id));
        btn.querySelector("span").textContent = f.geometry_edited ? "已修正" : "逐层匹配";
        btn.querySelector("output").textContent = f.slice_boxes[current].score.toFixed(2);
    }
    trend();
    const f = chosen(), view = geometry(current);
    const box = view.displayedBoxOnSlice(f);
    const pos = view.centerFromBbox(box);
    const mm = n => (n/10).toFixed(1);
    byId("selected").textContent = "候选 " + selected + " 的标注";
    byId("source").textContent = f.geometry_edited ? "医生修正框" : "逐层检测框";
    byId("center").textContent = mm(pos.x-50) + ", " + mm(pos.y-50);
    byId("size").textContent = mm(box.x2-box.x1) + " × " + mm(box.y2-box.y1);
    byId("correct").textContent = f.geometry_edited ? "撤销修正" : "模拟医生修正";
    byId("note").textContent = f.geometry_edited
        ? "实线为修正框，虚线为逐层检测框。切换切片，修正框依然优先显示。"
        : "以当前切片为基准，模拟一次三维框修正。切换切片可对比原始位置。";
}

function selectSlice(i) {
    current = Math.min(count-1,Math.max(0,i));
    render();
}

function svgPoint(svg,event) {
    const point = svg.createSVGPoint();
    point.x = event.clientX; point.y = event.clientY;
    return point.matrixTransform(svg.getScreenCTM().inverse());
}

strip.innerHTML = `<button id="prev" class="arrow" aria-label="上一层">‹</button>` +
    tracks[0].slice_boxes.map((_, i) => `<button class="thumb" data-index="${i}" aria-label="切片 ${i+1}">
       <svg viewBox="50 25 500 300" aria-hidden="true"></svg><span>${pad(i)}</span></button>`).join("") +
    `<button id="next" class="arrow" aria-label="下一层">›</button>`;
strip.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (button) selectSlice(button.id === "prev" ? current-1 :
                             button.id === "next" ? current+1 : Number(button.dataset.index));
});
document.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        selectSlice(current + (event.key === "ArrowLeft" ? -1 : 1));
    }
});
frame.addEventListener("click", event => {
    const item = geometry(current).findFindingAtPoint(svgPoint(frame,event));
    if (item) { selected = item.nodule_id; render(); }
});
chart.addEventListener("click", event => selectSlice(Math.round((svgPoint(chart,event).x-16)/43.5)));
for (const id of ["A","B"]) byId("pick"+id).onclick = () => { selected = id; render(); };
byId("correct").onclick = () => {
    const f = chosen(), view = geometry(current);
    if (f.geometry_edited) {
        f.bbox_3d = f.original;
        delete f.original;
        f.geometry_edited = false;
    } else {
        const box = view.displayedBoxOnSlice(f);
        f.original = f.bbox_3d;
        f.bbox_3d = view.bboxFromCorners(
            {x:box.x1-9, y:box.y1-12}, {x:box.x2+13, y:box.y2+5}, box.z1, box.z2);
        f.geometry_edited = true;
    }
    render();
};
byId("reset").onclick = () => {tracks = demoTracks(); selected = "A"; selectSlice(3);};
render();
