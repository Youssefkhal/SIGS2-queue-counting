"""Build a local, privacy-preserving review page for the 21 ground-truth frames.

Run from the project root: python tools/prepare_gt_review.py
Requires Pillow. Writes frame crops and an annotation page under out/gt/review_local.
The original counts_template.csv and contact sheets are left unchanged.
"""
from __future__ import annotations

import html
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "out" / "gt"
OUTPUT = GT / "review_local"
CAMERAS = ("ch9", "ch11")
TIMES = tuple(range(0, 601, 30))
COLUMNS = 2
ROWS_PER_FULL_SHEET = 3


def make_crops() -> list[tuple[int, int, str, str]]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records: list[tuple[int, int, str, str]] = []
    for camera in CAMERAS:
        index = 0
        for sheet_path in sorted(GT.glob(f"{camera}_sheet_*.png")):
            with Image.open(sheet_path) as sheet:
                cell_width = sheet.width // COLUMNS
                rows = ROWS_PER_FULL_SHEET if sheet.height > 1500 else 2
                cell_height = sheet.height // rows
                slots = min(COLUMNS * rows, len(TIMES) - index)
                for position in range(slots):
                    if index >= len(TIMES):
                        break
                    x = (position % COLUMNS) * cell_width
                    y = (position // COLUMNS) * cell_height
                    seconds = TIMES[index]
                    filename = f"{camera}_{index:02d}_{seconds:03d}s.jpg"
                    with Image.open(sheet_path) as source:
                        crop = source.crop((x, y, x + cell_width, y + cell_height))
                        crop.save(OUTPUT / filename, quality=94, optimize=True)
                    records.append((index, seconds, camera, filename))
                    index += 1
        if index != len(TIMES):
            raise RuntimeError(f"{camera}: expected {len(TIMES)} frames, found {index}")
    return records


def make_page(records: list[tuple[int, int, str, str]]) -> None:
    cards = []
    for index, seconds, camera, filename in records:
        safe_name = html.escape(filename, quote=True)
        cards.append(f'''<section class="card" data-index="{index}" data-camera="{camera}">
<h2>#{index:02d} · {seconds} seconds · {camera}</h2>
<a href="{safe_name}" target="_blank"><img loading="lazy" src="{safe_name}" alt="{camera}, {seconds} second frame with draft polygon"></a>
<label>People counted inside the green polygon (ground point): <input class="count" type="number" min="0" step="1" inputmode="numeric"></label>
<label>Confidence <select class="confidence"><option value="">Select</option><option>High</option><option>Medium</option><option>Low</option></select></label>
<label>Note / ambiguous or occluded people <input class="note" type="text"></label>
</section>''')
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SIGS2 local ground-truth review</title><style>
body{font:16px system-ui,sans-serif;max-width:1200px;margin:auto;padding:20px;color:#18212f}header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccd3dd;padding:12px;z-index:2}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}.card{border:1px solid #ccd3dd;border-radius:8px;padding:12px}.card img{width:100%;height:auto;display:block}.card label{display:block;margin-top:8px}.card input[type=text]{width:60%}button{padding:8px 12px;margin-right:8px}.warning{background:#fff5dc;padding:12px;border-left:4px solid #d69e00}
</style></head><body><header><h1>Local ground-truth count review</h1><p class="warning"><strong>Draft only.</strong> Count people whose ground-contact point is inside the green polygon. Polygon sign-off (Q1) and staff rule (Q2) are still open. The proposed rule is passengers only, staff excluded; confirm that before treating counts as official. Review each image manually; progress saves to this browser's local storage. No images are uploaded by this page.</p><button onclick="saveDraft()">Save draft</button><button onclick="downloadCsv()">Download draft CSV</button><button onclick="window.print()">Print</button><span id="status"></span></header><p>Review all 21 timestamps for both cameras. Add a note for any count made uncertain by overlap, occlusion, or staff classification. Fill adjudication only after a second review; this tool exports an empty adjudicated column.</p><div class="grid">''' + "\n".join(cards) + '''</div><script>
const key='sigs2_gt_review_v1';
function payload(){return [...document.querySelectorAll('.card')].map(c=>({index:c.dataset.index,seconds:c.querySelector('h2').textContent.split('·')[1].trim().split(' ')[0],camera:c.dataset.camera,count:c.querySelector('.count').value,confidence:c.querySelector('.confidence').value,note:c.querySelector('.note').value}));}
function saveDraft(){try{localStorage.setItem(key,JSON.stringify(payload()));document.getElementById('status').textContent=' Saved locally in this browser.';}catch(e){document.getElementById('status').textContent=' Browser storage unavailable; use Download draft CSV before closing.';}}
function loadDraft(){try{const a=JSON.parse(localStorage.getItem(key)||'[]');for(const r of a){const c=document.querySelector(`.card[data-index="${r.index}"][data-camera="${r.camera}"]`);if(c){c.querySelector('.count').value=r.count||'';c.querySelector('.confidence').value=r.confidence||'';c.querySelector('.note').value=r.note||'';}}}catch(e){document.getElementById('status').textContent=' Browser storage unavailable; download a draft CSV before closing.';}}
function downloadCsv(){saveDraft();const a=payload();const times=[...new Set(a.map(r=>Number(r.seconds)))].sort((x,y)=>x-y);const q=(s)=>'"'+String(s??'').replaceAll('"','""')+'"';const lines=['index,seconds,n_ch9,n_ch11,adjudicated,notes'];times.forEach((sec,i)=>{const x=a.find(r=>Number(r.seconds)===sec&&r.camera==='ch9');const y=a.find(r=>Number(r.seconds)===sec&&r.camera==='ch11');const notes=[x&&`ch9 ${x.confidence||'unrated'}: ${x.note}`,y&&`ch11 ${y.confidence||'unrated'}: ${y.note}`].filter(Boolean).join(' | ');lines.push([i,sec,x?.count||'',y?.count||'','',q(notes)].join(','));});const blob=new Blob([lines.join('\n')+'\n'],{type:'text/csv'});const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='counts_draft_review.csv';link.click();URL.revokeObjectURL(link.href);}
document.querySelectorAll('input,select').forEach(e=>e.addEventListener('change',saveDraft));loadDraft();
</script></body></html>'''
    (OUTPUT / "annotation_review.html").write_text(page, encoding="utf-8")
    (OUTPUT / "README.md").write_text("""# Local count review\n\nOpen `annotation_review.html` in a browser on this computer. Review the 42 frame cards, enter counts, then choose **Download draft CSV**. Progress autosaves to this browser when storage is available; download a draft before closing as a backup. The page loads local images only and does not upload them.\n\nUse the plan's ground-contact-point rule and record ambiguity in notes. The green polygons are still drafts, and the proposed passengers-only/staff-excluded rule needs confirmation. The downloaded file is a draft; it is not adjudicated ground truth until reviewed and signed off. The original `counts_template.csv` is unchanged.\n""", encoding="utf-8")


if __name__ == "__main__":
    crops = make_crops()
    make_page(crops)
    print(f"Created {OUTPUT / 'annotation_review.html'}")
    print(f"Frame crops: {len(crops)}")
