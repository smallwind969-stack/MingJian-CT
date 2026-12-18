"use strict";

// Geometry-only port of the workbench's templates/index.html. The six
// functions below are kept intact; state is scoped to this one viewer.
function reviewGeometry(findings, currentIdx, selectedId) {
    function bboxFromCorners(a, b, z1 = currentIdx, z2 = currentIdx) {
        const x1 = Math.min(a.x, b.x);
        const y1 = Math.min(a.y, b.y);
        const x2 = Math.max(a.x, b.x);
        const y2 = Math.max(a.y, b.y);
        const startZ = Math.min(Number(z1), Number(z2));
        const endZ = Math.max(Number(z1), Number(z2));
        return { x1, y1, x2, y2, z1: startZ, z2: endZ };
    }

    function centerFromBbox(bbox) {
        return {
            x: Math.round((Number(bbox.x1) + Number(bbox.x2)) / 2),
            y: Math.round((Number(bbox.y1) + Number(bbox.y2)) / 2),
            slice_idx: Math.round((Number(bbox.z1) + Number(bbox.z2)) / 2)
        };
    }

    function bboxForFinding(f) {
        if (f.bbox_3d && Number.isFinite(Number(f.bbox_3d.x1))) return f.bbox_3d;
        const x = Number(f.x ?? 256);
        const y = Number(f.y ?? 256);
        const z = Number(f.slice_idx ?? currentIdx);
        if (f.geometry_kind === "point") return {x1:x, y1:y, x2:x, y2:y, z1:z, z2:z};
        return { x1: x - 15, y1: y - 15, x2: x + 15, y2: y + 15, z1: z, z2: z };
    }

    function visibleFindingsOnSlice() {
        // Draw the selected candidate last so overlapping boxes respect focus in both painting and hit testing.
        return findings.filter(f => {
            const b = bboxForFinding(f);
            if (!f.geometry_edited && f.slice_boxes?.length && currentIdx !== f.slice_idx
                    && !f.slice_boxes.some(item => item.slice_index === currentIdx)) return false;
            return (f.status !== "dismissed" || f.nodule_id === selectedId)
                && currentIdx >= Number(b.z1) && currentIdx <= Number(b.z2);
        }).sort((a, b) => Number(a.nodule_id === selectedId) - Number(b.nodule_id === selectedId));
    }

    function findFindingAtPoint(point) {
        const visible = visibleFindingsOnSlice();
        for (let i = visible.length - 1; i >= 0; i--) {
            const f = visible[i];
            if (f.geometry_kind === 'point' && Math.hypot(point.x - f.x, point.y - f.y) <= 6) return f;
            const b = displayedBoxOnSlice(f);
            if (point.x >= Number(b.x1) && point.x <= Number(b.x2) && point.y >= Number(b.y1) && point.y <= Number(b.y2)) {
                return f;
            }
        }
        return null;
    }

    function displayedBoxOnSlice(f) {
        const base = bboxForFinding(f);
        const entry = (f.slice_boxes || []).find(item => item.slice_index === currentIdx);
        if (!entry || f.geometry_edited) return base;
        const [x1, y1, x2, y2] = entry.bbox_xyxy;
        return {...base, x1, y1, x2, y2};
    }

    return {bboxFromCorners, centerFromBbox, bboxForFinding, visibleFindingsOnSlice,
            findFindingAtPoint, displayedBoxOnSlice};
}

// Synthetic, ordered observations. x, y, width, height in grid units, then
// confidence. We deliberately reverse the input order when the scores cross.
function demoTracks() {
    const left = [
        [200, 154, 72, 62, 0.90], [209, 161, 95, 78, 0.85],
        [220, 168, 112, 97, 0.78], [236, 177, 126, 113, 0.68],
        [253, 182, 119, 99, 0.63], [265, 189, 96, 82, 0.54],
        [271, 194, 74, 66, 0.49]
    ];
    const right = [
        [420, 213, 67, 51, 0.52], [413, 198, 80, 65, 0.59],
        [403, 183, 98, 77, 0.66], [392, 168, 111, 95, 0.75],
        [382, 156, 119, 86, 0.81], [369, 149, 106, 73, 0.87],
        [364, 142, 79, 57, 0.93]
    ];
    const tracks = [[], []];
    for (let i = 0; i < left.length; i++) {
        const pair = [left[i], right[i]].sort((a,b) => b[4] - a[4]);
        if (i) {
            const [a,b] = tracks.map(track => track[i-1]);
            // For these two adjacent, always-detected observations the
            // one-to-one assignment has exactly two possible permutations.
            const forward = pairQuality(a,pair[0]) + pairQuality(b,pair[1]);
            const reverse = pairQuality(a,pair[1]) + pairQuality(b,pair[0]);
            if (reverse > forward) pair.reverse();
            if (!pairQuality(a,pair[0]) || !pairQuality(b,pair[1])) {
                throw new Error("Invalid synthetic pair");
            }
        }
        tracks.forEach((track, k) => track.push(pair[k]));
    }
    return tracks.map((track, i) => {
        const boxes = track.map(([x,y,w,h,score], z) => ({
            slice_index: z, bbox_xyxy: [x-w/2, y-h/2, x+w/2, y+h/2], score
        }));
        const [x1, y1, x2, y2] = boxes[3].bbox_xyxy;
        return { nodule_id: i ? "B" : "A", slice_idx: 3,
                 bbox_3d: {x1, y1, x2, y2, z1: 0, z2: boxes.length - 1},
                 slice_boxes: boxes, geometry_edited: false };
    });
}

// Same IoU + distance score as axial_tracks. Assumes a square grid
// (0.1 mm per unit) and a 1 mm gap between consecutive slices. For general
// volumes, missing detections and global assignment see the Python package.
function pairQuality([ax,ay,aw,ah], [bx,by,bw,bh]) {
    const dx = Math.max(0, Math.min(ax+aw/2,bx+bw/2)-Math.max(ax-aw/2,bx-bw/2));
    const dy = Math.max(0, Math.min(ay+ah/2,by+bh/2)-Math.max(ay-ah/2,by-bh/2));
    const iou = dx*dy / (aw*ah+bw*bh-dx*dy);
    const diameter = Math.sqrt(Math.min(aw*ah,bw*bh)) * 0.1;
    const distance = Math.hypot(ax-bx,ay-by) * 0.1;
    if (iou < 0.15 || distance > 0.75*diameter) return 0;
    return iou + 0.25 * Math.max(0, 1 - distance/diameter);
}
