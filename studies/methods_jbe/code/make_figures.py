"""Generate the manuscript figures (SVG) for the NEUROSYNC JBE paper.

Figure 1: neurosync_session_flow.svg       (Section 3.3)
Figure 2: neurosync_system_overview.svg    (Section 4)
Figure 3: neurosync_traceability_summary.svg (Section 7)

All numbers are taken from the manuscript text and tables. Run from this folder:
    python3 make_figures.py
then export each SVG to PDF with Inkscape.
"""
from xml.sax.saxutils import escape

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
NAVY, SLATE, MUTED, LINE, PANEL = "#13294B", "#3D6A93", "#56687A", "#D5DFE8", "#F4F7FA"
GREEN, GREEN_BG, RED, BLUE, AMBER, PURPLE = "#2E9E6B", "#EAF6EF", "#D9483B", "#2F6FDE", "#C9801E", "#7A5CC9"


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}">\n<defs>\n'
            '<linearGradient id="band" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#D9483B"/>'
            '<stop offset="0.5" stop-color="#D9483B"/><stop offset="0.5" stop-color="#2F6FDE"/><stop offset="1" stop-color="#2F6FDE"/></linearGradient>\n'
            '<pattern id="hatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect width="10" height="10" fill="#EEF2F6"/><line x1="0" y1="0" x2="0" y2="10" stroke="#C3CFDB" stroke-width="4"/></pattern>\n'
            f'<marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{SLATE}"/></marker>\n'
            f'</defs>\n<rect width="{w}" height="{h}" fill="#FFFFFF"/>\n{body}</svg>\n')


def text(x, y, s, size=20, weight="400", fill=NAVY, anchor="start", style=""):
    st = f' font-style="{style}"' if style else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{st}>{escape(s)}</text>\n'


def rect(x, y, w, h, fill=PANEL, stroke=LINE, rx=16, sw=2):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>\n'


def check(x, y, color=GREEN, s=1.0):
    return (f'<path d="M{x},{y} l{7*s},{7*s} l{13*s},{-15*s}" stroke="{color}" stroke-width="{5*s}" fill="none" '
            'stroke-linecap="round" stroke-linejoin="round"/>\n')


def header(title, subtitle):
    return text(56, 70, title, 44, "700") + text(56, 108, subtitle, 23, fill=MUTED)


STAGES = [  # name, description lines, duration, header colour, fill pattern for timing
    ("Entry survey", ["Self-report baseline,", "completed in the", "chamber"], "self-paced", "#56687A"),
    ("Acclimation", ["Timed settling under", "the assigned light"], "150 s", "#7590AB"),
    ("Eyes-open rest", ["Resting baseline", "recording"], "300 s", SLATE),
    ("Task block 1", ["10 verbal-semantic", "items; nominal", "10-Hz binaural beats"], "10 × 60 s", NAVY),
    ("Interim survey", ["Post-task 1", "self-report"], "self-paced", "#56687A"),
    ("Task block 2", ["10 visuospatial items;", "nominal 40-Hz", "binaural beats"], "10 × 60 s", NAVY),
    ("Final survey", ["Post-task 2", "self-report"], "self-paced", "#56687A"),
]


# ------------------------------------------------------------------ Figure 1
def figure1():
    W, H = 1840, 860
    b = header("NEUROSYNC experimental session flow",
               "Fixed stage order under the assigned red or blue chromatic ambient lighting.")
    b += text(56, 160, "Assigned lighting (red or blue) held constant for the whole session", 20, fill=MUTED)
    b += f'<rect x="56" y="172" width="1728" height="12" rx="6" fill="url(#band)"/>\n'
    cw, gap, x0, y0, ch = 228, 22, 56, 206, 262
    for i, (name, lines, dur, col) in enumerate(STAGES):
        x = x0 + i * (cw + gap)
        b += rect(x, y0, cw, ch, fill="#FFFFFF", stroke=LINE)
        b += f'<path d="M{x},{y0+16} a16,16 0 0 1 16,-16 h{cw-32} a16,16 0 0 1 16,16 v28 h{-cw} z" fill="{col}"/>\n'
        b += text(x + cw / 2, y0 + 30, f"Stage {i+1}", 19, "700", "#FFFFFF", "middle")
        b += text(x + cw / 2, y0 + 82, name, 24, "700", NAVY, "middle")
        for j, ln in enumerate(lines):
            b += text(x + cw / 2, y0 + 118 + j * 25, ln, 19, fill=MUTED, anchor="middle")
        timed = dur != "self-paced"
        b += rect(x + 24, y0 + ch - 54, cw - 48, 36, fill=(SLATE if timed else "url(#hatch)"), stroke="none", rx=18)
        b += text(x + cw / 2, y0 + ch - 29, dur, 19, "700", "#FFFFFF" if timed else NAVY, "middle")
        if i < len(STAGES) - 1:
            ax = x + cw + 2
            b += f'<path d="M{ax},{y0+ch/2} h{gap-6}" stroke="{SLATE}" stroke-width="4" marker-end="url(#arr)"/>\n'
    # acclimation bracket over stages 1-2
    xb1, xb2, yb = x0 + 6, x0 + 2 * cw + gap - 6, y0 + ch + 14
    b += f'<path d="M{xb1},{yb} v12 H{xb2} v-12" stroke="{GREEN}" stroke-width="4" fill="none"/>\n'
    b += text(xb2 + 16, yb + 18, "Acclimation under the assigned light ≈ 7.5 min (entry survey + 150-s timed stage)", 20, "700", "#1F6E49")
    # timing legend
    b += rect(1290, 141, 34, 24, fill=SLATE, stroke="none", rx=12) + text(1332, 160, "timed by web application", 18, fill=MUTED)
    b += rect(1560, 141, 34, 24, fill="url(#hatch)", stroke="none", rx=12) + text(1602, 160, "participant-paced", 18, fill=MUTED)
    # acquisition panel
    py = 540
    b += rect(56, py, 1728, 280)
    b += text(88, py + 44, "Parallel acquisition", 26, "700")
    b += text(88, py + 78, "External systems recorded in parallel; records are linked to stages by session ID and survey-submission timestamps.", 20, fill=MUTED)
    chips = [("EEG", "Muse S headband", "4 channels · 256 Hz", "#22A39A"),
             ("Peripheral physiology", "Empatica EmbracePlus", "EDA · BVP · temperature · motion", "#F2A541"),
             ("Participant video", "CZUR Halo webcam", "one video per session", "#53636F"),
             ("Surveys", "Google Forms", "entry · interim · final", "#8A9BAC")]
    cw2, g2 = 392, 24
    for i, (t1, t2, t3, col) in enumerate(chips):
        x = 88 + i * (cw2 + g2)
        b += rect(x, py + 100, cw2, 108, fill="#FFFFFF", stroke=LINE, rx=14)
        b += f'<rect x="{x}" y="{py+100}" width="10" height="108" rx="5" fill="{col}"/>\n'
        b += text(x + 28, py + 134, t1, 22, "700") + text(x + 28, py + 164, t2, 18, fill=MUTED) + text(x + 28, py + 190, t3, 18, fill=MUTED)
    b += text(88, py + 248, "The web application (Firefox, Windows 11) controlled stage order, timers, and audio playback; it did not store task or survey responses.", 19, fill=MUTED, style="italic")
    return svg(W, H, b)


# ------------------------------------------------------------------ Figure 2
def figure2():
    W, H = 1840, 850
    b = header("NEUROSYNC protocol-to-data architecture",
               "Three evidence layers, each archived separately and cited for its own question, linked by two keys.")
    layers = [
        ("Procedural-record layer", "#23466E", "Protocol record", "Archived: protocols.io (DOI)",
         "What was the study designed to do?",
         ["Study rationale", "Red and blue lighting conditions", "Task pairing with binaural-beat audio", "Stage order"]),
        ("Implementation layer", "#8C3352", "Web workflow", "Archived: GitHub repository and Zenodo release",
         "What was programmed to run?",
         ["Stage routes and transitions", "Programmed timers", "Survey links", "Task and audio assets"]),
        ("Session-archive layer", "#2B6B4F", "Session archive", "Archived: Zenodo (non-video, restricted); video local",
         "What was recorded and retained?",
         ["Surveys, EEG, physiology, and video", "Survey-submission timestamps", "Presence and usability flags", "Operator log"]),
    ]
    cw, gap, x0, y0, ch = 556, 30, 56, 146, 420
    for i, (hdr, col, title, src, q, items) in enumerate(layers):
        x = x0 + i * (cw + gap)
        b += rect(x, y0, cw, ch, fill="#FFFFFF", stroke=col, sw=3)
        b += f'<path d="M{x},{y0+16} a16,16 0 0 1 16,-16 h{cw-32} a16,16 0 0 1 16,16 v40 h{-cw} z" fill="{col}"/>\n'
        b += text(x + cw / 2, y0 + 37, hdr, 23, "700", "#FFFFFF", "middle")
        b += text(x + 32, y0 + 102, title, 28, "700")
        b += text(x + 32, y0 + 134, src, 18, fill=MUTED)
        b += rect(x + 24, y0 + 154, cw - 48, 54, fill="#EAF1F9", stroke="none", rx=12)
        b += text(x + 44, y0 + 189, q, 21, "700", col)
        b += text(x + 32, y0 + 248, "CONTAINS", 15, "700", MUTED)
        for j, it in enumerate(items):
            y = y0 + 284 + j * 32
            b += f'<circle cx="{x+40}" cy="{y-6}" r="4" fill="{col}"/>\n' + text(x + 54, y, it, 20, fill="#2B3A4A")
    # linkage keys
    ky = 600
    b += text(56, ky, "Linkage keys", 26, "700")
    # key 1: stage identity, spans all three layers
    for i in range(3):
        cx = x0 + i * (cw + gap) + cw / 2
        b += f'<path d="M{cx},{y0+ch+4} V{ky+24}" stroke="{SLATE}" stroke-width="3" stroke-dasharray="6 5"/>\n'
    k1 = ky + 24
    b += rect(56, k1, 1728, 112, fill="#FFFFFF", stroke=LINE, rx=14)
    b += rect(72, k1 + 16, 210, 44, fill=NAVY, stroke="none", rx=22) + text(177, k1 + 45, "Stage identity", 20, "700", "#FFFFFF", "middle")
    names = ["Entry survey", "Acclimation", "Eyes-open rest", "Task block 1", "Interim survey", "Task block 2", "Final survey"]
    sx, sw_, sg = 300, 196, 12
    for i, n in enumerate(names):
        x = sx + i * (sw_ + sg)
        b += rect(x, k1 + 16, sw_, 44, fill="#EAF1F9", stroke="none", rx=10) + text(x + sw_ / 2, k1 + 45, n, 18, "700", NAVY, "middle")
    b += text(72, k1 + 94, "The same seven stages are named in the protocol record, implemented as routes and timers, and anchored in each session by survey timestamps.", 19, fill=MUTED)
    # key 2: session identifier, within the archive
    k2 = k1 + 128
    b += rect(56, k2, 1728, 76, fill="#FFFFFF", stroke=LINE, rx=14)
    b += rect(72, k2 + 16, 210, 44, fill="#2B6B4F", stroke="none", rx=22) + text(177, k2 + 45, "Session ID", 20, "700", "#FFFFFF", "middle")
    mono = 'font-family="Menlo, Consolas, Courier New, monospace"'
    b += (f'<text x="300" y="{k2+47}" font-size="24" font-weight="700" {mono}><tspan fill="{NAVY}">P01–P40</tspan>'
          f'<tspan fill="#7F93A8">_</tspan><tspan fill="{RED}">red</tspan><tspan fill="#7F93A8">|</tspan>'
          f'<tspan fill="{BLUE}">blue</tspan><tspan fill="#7F93A8">_</tspan><tspan fill="#1E6E8C">t1–t4</tspan></text>\n')
    b += text(640, k2 + 46, "links each session's lighting group, time-of-day stratum, and all of its records in the archive.", 19, fill=MUTED)
    return svg(W, H, b)


# ------------------------------------------------------------------ Figure 3
def figure3():
    W, H = 1840, 1070
    b = header("NEUROSYNC traceability evidence",
               "Results of the five assessment criteria (i)–(v) for the 40-session cohort (Section 7).")
    # ---- Panel A: (i) stage identity, (ii) timing
    ay = 136
    b += rect(56, ay, 1728, 318)
    b += text(88, ay + 44, "(i) Stage identity and (ii) stage timing", 26, "700")
    names = ["Entry survey", "Acclimation", "Eyes-open rest", "Task block 1", "Interim survey", "Task block 2", "Final survey"]
    cw, gap, x0, cy = 220, 20, 88, ay + 66
    xs = [x0 + i * (cw + gap) for i in range(7)]
    for i, n in enumerate(names):
        b += rect(xs[i], cy, cw, 56, fill="#FFFFFF", stroke=LINE, rx=12)
        b += text(xs[i] + cw / 2, cy + 35, n, 20, "700", NAVY, "middle")
        if i < 6:
            b += f'<path d="M{xs[i]+cw+2},{cy+28} h{gap-6}" stroke="{SLATE}" stroke-width="3" marker-end="url(#arr)"/>\n'
    # timing brackets between survey submissions
    by_ = cy + 70
    spans = [(1, 4, "Entry → interim submission", "minimum 17.7 min (timed stages 17.5 min); median 19.5"),
             (5, 6, "Interim → final submission", "minimum 12.1 min (timed stages 10 min); median 13.7")]
    for s, e, l1, l2 in spans:
        xa, xb = xs[s] + 4, xs[e] + cw - 4
        b += f'<path d="M{xa},{by_} v12 H{xb} v-12" stroke="{GREEN}" stroke-width="4" fill="none"/>\n'
        b += text(xa, by_ + 42, l1, 19, "700", "#1F6E49") + text(xa, by_ + 66, l2, 18, fill=MUTED)
    b += check(96, ay + 248) + text(130, ay + 256, "(i) All seven stages identified in the protocol record and mapped, in the same order, to the implemented web workflow.", 20)
    b += check(96, ay + 284) + text(130, ay + 292, "(ii) No session shorter than its timed stages between survey submissions (0/40).", 20)

    # ---- Panel B: (iii) linkage, (iv) presence and usability
    py, bw = 486, 1010
    b += rect(56, py, bw, 520)
    b += text(88, py + 44, "(iii) Linkage and (iv) presence and usability", 26, "700")
    b += text(88, py + 74, "Sessions in which each record is present and linked to the session identifier (n = 40).", 18, fill=MUTED)
    rows = [("Lighting group and time-of-day stratum", 40, "", False), ("Entry, interim, and final surveys", 40, "", False),
            ("Peripheral physiology", 40, "", False), ("Participant video", 40, "", False),
            ("Session metadata and timestamps", 40, "", False), ("EEG record retained", 39, "P01 invalid", False),
            ("Usable EEG in both task blocks", 38, "P01, P03", False),
            (None, 0, "", False),
            ("Core traceability (required non-EEG records)", 40, "", True),
            ("Extended traceability (+ task-block EEG)", 38, "", True)]
    lx, bx, bl, y = 88, 540, 300, py + 116
    for lab, n, note, bold in rows:
        if lab is None:
            b += f'<line x1="88" y1="{y-18}" x2="{56+bw-32}" y2="{y-18}" stroke="{LINE}" stroke-width="2"/>\n'
            y += 8
            continue
        b += text(lx, y + 7, lab, 20, "700" if bold else "400")
        b += f'<rect x="{bx}" y="{y-10}" width="{bl}" height="20" rx="10" fill="#E3EAF1"/>\n'
        col = (GREEN if n == 40 else AMBER) if bold else ("#1E6E8C" if n == 40 else AMBER)
        b += f'<rect x="{bx}" y="{y-10}" width="{bl*n/40:.1f}" height="20" rx="10" fill="{col}"/>\n'
        b += text(bx + bl + 14, y + 7, f"{n}/40", 20, "700")
        if note:
            b += text(bx + bl + 84, y + 7, note, 17, fill=MUTED)
        y += 44

    # ---- Panel C: (v) operator-logged events
    cx0, cwid = 1096, 688
    b += rect(cx0, py, cwid, 520)
    b += text(cx0 + 32, py + 44, "(v) Operator-logged events", 26, "700")
    b += text(cx0 + 32, py + 74, "Contemporaneous log, linked to each session as annotations.", 18, fill=MUTED)
    tiles = [("40 / 40", "sessions covered by the log"), ("25", "sessions with ≥ 1 event")]
    for i, (big, lab) in enumerate(tiles):
        x = cx0 + 32 + i * 316
        b += rect(x, py + 96, 300, 100, fill="#FFFFFF", stroke=LINE, rx=14)
        b += text(x + 20, py + 150, big, 40, "700", "#1E6E8C") + text(x + 20, py + 180, lab, 17, fill=MUTED)
    cats = [("EEG interruption or channel issue", 18), ("Survey delayed or out of sequence", 8),
            ("Platform crash or restart", 4), ("Video or webcam interruption", 4), ("Audio or headphone disruption", 2)]
    b += text(cx0 + 32, py + 236, "Sessions per event category (a session may have several)", 17, fill=MUTED)
    cbx, cbl = cx0 + 380, 210
    for i, (lab, n) in enumerate(cats):
        y = py + 272 + i * 40
        b += text(cx0 + 32, y + 6, lab, 18)
        b += f'<rect x="{cbx}" y="{y-9}" width="{cbl}" height="18" rx="9" fill="#E3EAF1"/>\n'
        b += f'<rect x="{cbx}" y="{y-9}" width="{cbl*n/40:.1f}" height="18" rx="9" fill="#53636F"/>\n'
        b += text(cbx + cbl + 12, y + 6, str(n), 18, "700")
    b += text(cx0 + 32, py + 490, "Two raw survey timestamps corrected (P03, P05); raw exports kept.", 17, fill=MUTED, style="italic")
    b += text(56, 1044, "The assessment concerns record linkage, completeness, and provenance; it does not establish signal validity or lighting or auditory effects.", 19, fill=MUTED, style="italic")
    return svg(W, H, b)


if __name__ == "__main__":
    for name, fn in (("neurosync_session_flow", figure1), ("neurosync_system_overview", figure2),
                     ("neurosync_traceability_summary", figure3)):
        open(f"{name}.svg", "w", encoding="utf-8").write(fn())
        print("wrote", name + ".svg")
