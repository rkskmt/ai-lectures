"""Build the NN lecture SVGs with python tools/nn_diagrams.py.

Keep the geometry independent of the values. Each wire has a fixed junction
where a parameter enters in Forward and its derivative leaves in Backward.
"""
from base64 import b64encode
from io import BytesIO
from pathlib import Path
import re
from xml.sax.saxutils import escape

from fontTools import subset
from fontTools.ttLib import TTFont
from matplotlib import get_data_path

ROOT = Path(__file__).resolve().parents[1]
IMGS = ROOT / "imgs"
SANS = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
DOUBLE = ROOT / "_extensions/rkskmt/cleanslidekit/double-struck.woff2"


def font_style(characters):
    """Standalone image documents cannot use the enclosing slide's fonts."""
    # Vector symbols are double-struck letters (U+1D538..U+1D56B), drawn with the theme's font.
    double = {c for c in characters if 0x1D538 <= ord(c) <= 0x1D56B}
    regular = characters - double
    font = TTFont(SANS, recalcTimestamp=False)
    missing = regular - set(map(chr, font.getBestCmap()))
    if double:
        missing |= double - set(map(chr, TTFont(DOUBLE).getBestCmap()))
    if missing:
        raise ValueError(f"Missing diagram glyphs: {missing}")
    options = subset.Options()
    options.name_IDs += [13, 14]  # Preserve the license and its URL inside the subset.
    options.drop_tables += ["FFTM"]
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(text="".join(sorted(regular)))
    subsetter.subset(font)
    font.flavor = "woff"
    buffer = BytesIO()
    font.save(buffer)
    data = b64encode(buffer.getvalue()).decode("ascii")
    css = f"@font-face{{font-family:NN;src:url(data:font/woff;base64,{data}) format('woff')}}"
    if double:
        data = b64encode(DOUBLE.read_bytes()).decode("ascii")
        css += (f"@font-face{{font-family:NNMath;src:url(data:font/woff2;base64,{data}) format('woff2');"
                "size-adjust:115%}")
    return f"<style>{css}</style>"


BLUE = "#123ba2"
GREEN = "#087453"
RED = "#bb3026"
ORANGE = "#b85408"
INK = "#152440"
INPUT, HIDDEN, OUTPUT = "#e1f5ff", "#ffead1", "#fff4e1"


class Diagram:
    def __init__(self, width, height):
        self.characters = set()
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'font-family="NN, NNMath, sans-serif" text-anchor="middle" fill="none">',
            '<defs>',
            '<pattern id="hatch" width="10" height="10" patternUnits="userSpaceOnUse">'
            '<path d="M0 10L10 0" stroke="#52627d" opacity=".08"/></pattern>',
        ]
        for color in (BLUE, GREEN, RED, ORANGE):
            self.parts.append(f'<marker id="a{color[1:]}" viewBox="0 0 10 10" refX="9" refY="5" '
                              f'markerWidth="4" markerHeight="4" orient="auto-start-reverse">'
                              f'<path d="M0 0L10 5L0 10Z" fill="{color}"/></marker>')
        self.parts.append('</defs>')

    def save(self, name):
        (IMGS / f"nn-{name}.svg").write_text("\n".join([self.parts[0], font_style(self.characters), *self.parts[1:], "</svg>", ""]), encoding="utf-8")

    def text(self, x, y, label, size=24, color=INK, anchor="middle"):
        # Layer indices use superscript square brackets, node indices use subscripts.
        self.characters.update(label)
        # Restore the baseline after each index, including consecutive indexed terms.
        chunks = re.split(r"(\[\d+\])", escape(label))
        content = chunks[0]
        for index, rest in zip(chunks[1::2], chunks[2::2]):
            content += (f'<tspan dy="-{size*.36:g}" font-size="{size*.68:g}">{index}</tspan>'
                        f'<tspan dy="{size*.36:g}">{rest}</tspan>')
        self.parts.append(f'<text x="{x}" y="{y+round(size*.34)}" font-size="{size}" '
                          f'text-anchor="{anchor}" fill="{color}">{content}</text>')

    def path(self, d, color=BLUE, arrow="end"):
        marker = f' marker-{arrow}="url(#a{color[1:]})"' if arrow else ""
        self.parts.append(f'<path d="{d}" stroke="{color}" stroke-width="2.7" stroke-linecap="round"{marker}/>')

    def node(self, x, y, label, fill=INPUT, r=42, size=26, color=INK):
        one = label == "1"
        if one:
            r, fill = 28, "white"
        dash = ' stroke-dasharray="7 5"' if one else ""
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{BLUE}" '
                          f'stroke-width="2.5"{dash}/>')
        if not one:
            self.parts.append(f'<ellipse cx="{x}" cy="{y}" rx="{r+1}" ry="{r-1}" '
                              f'fill="url(#hatch)" stroke="{BLUE}" transform="rotate(-28 {x} {y})"/>')
        lines = label.split("\n")
        for i, line in enumerate(lines):
            self.text(x, y + (i-(len(lines)-1)/2)*(size+6), line, size, color)

    def box(self, x, y, label, width=124, fill="#f5eef8"):
        self.parts.append(f'<rect x="{x-width//2}" y="{y-33}" width="{width}" height="66" '
                          f'rx="5" fill="{fill}" stroke="{BLUE}" stroke-width="2.5"/>')
        self.text(x, y, label)

    def tap(self, x, y, label, side=-1, backward=False, size=24, distance=58, op="×"):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="11" fill="white" stroke="{BLUE}" stroke-width="2"/>')
        self.text(x, y, op, 20, BLUE)
        self.path(f"M{x} {y+side*(distance-18)}V{y+side*13}", RED if backward else GREEN, "start" if backward else "end")
        if backward:
            label = "∂ℓ/∂" + label
        self.text(x, y+side*distance, label, size, RED if backward else GREEN)

    def wire(self, before, after, backward=False, propagate=False, color=BLUE):
        # The input value is retained when only the parameter derivative is needed.
        self.path(before, RED if propagate else color, "start" if propagate else "")
        self.path(after, RED if backward else color, "start" if backward else "end")


def neuron(view):
    back = view == "backward"
    numeric = view in ("forward", "backward")
    compact = view == "single"
    g = Diagram(480 if compact else 955 if numeric else 790, 410)
    if view == "neuron":
        g.parts.append('<rect x="146" y="3" width="520" height="404" rx="23" stroke="#ce5637" stroke-width="2.5"/>')
        g.text(536, 38, "Neuron", 22, "#ad4125")
    g.node(62, 74, "x₁\n1.0" if numeric else "x₁", size=23)
    g.node(62, 207, "x₂\n0.5" if numeric else "x₂", size=23)
    g.node(62, 338, "1")
    g.node(412, 207, "p" if compact else "Σ", OUTPUT, 49, 32)
    rows = [
        (84, "M104 74Q154 74 201 84", "M229 86Q351 89 377 170", "w₁", "0.3", "1.0", "−0.4256"),
        (207, "M105 207H201", "M229 207H361", "w₂", "−0.2", "0.5", "−0.2128"),
        (328, "M91 338Q154 338 201 328", "M229 326Q351 323 377 244", "b", "0.1", "1", "−0.4256"),
    ]
    for y, before, after, name, weight, value, grad in rows:
        sign = 1 if name == "b" else -1
        g.wire(before, after, back)
        label = name
        if back:
            label += f" = {value} × δ ≈ {grad}"
        elif numeric:
            label += f" = {weight}"
        g.tap(215, y, label, sign, back, 19 if back else 24)
        if back:
            g.text(274, y-20 if name == "w₂" else y+sign*14, "δ", 21, RED)
    if not compact:
        g.node(603, 207, "σ", OUTPUT, 43, 32)
        g.path("M463 207H558", RED if back else BLUE, "start" if back else "end")
        g.text(510, 183, "δ" if back else "z", 25, RED if back else INK)
        if numeric:
            g.box(869, 207, "Loss ℓ")
            g.text(869, 102, "y = 1", 21)
            g.path("M869 122V172")
            g.path("M648 207H805", RED if back else BLUE, "start" if back else "end")
            g.text(725, 181, "∂ℓ/∂p" if back else "p", 24, RED if back else INK)
            if back:
                g.text(677, 305, "δ = ∂ℓ/∂z = p − y ≈ −0.4256", 23, RED)
            else:
                g.text(510, 237, "0.3", 21)
                g.text(725, 237, "≈ 0.5744", 21)
                g.text(869, 271, "≈ 0.5544", 21)
        else:
            g.path("M648 207H733")
            g.text(756, 207, "p", 28)
    g.save(view)


def two_layers(view):
    """Order the taps by source, before the connections cross."""
    parallel = view == "parallel"
    back = view in ("deltas", "gradients")
    values = view in ("values", "parameters", "gradients")
    g = Diagram(1060, 602)
    names = ("w₁₁", "w₁₂", "b₁", "w₂₁", "w₂₂", "b₂", "w₁", "w₂", "b")
    numbered = view not in ("parallel", "sigmoid")
    if numbered:
        names = tuple(f"{n}[{1 if i < 6 else 2}]" for i, n in enumerate(names))
    weights = ("0.3", "−0.2", "0.1", "−0.4", "0.6", "0", "0.5", "−0.3", "−0.1")
    gradients = ("−0.2438", "−0.1219", "−0.2438", "0", "0", "0", "−0.1463", "0", "−0.4875")
    labels = {
        "values": ("z₁[1] = 0.3\nh₁[1] = 0.3", "z₂[1] = −0.1\nh₂[1] = 0", "z[2] = 0.05\np ≈ 0.5125"),
        "gradients": ("δ₁[1]\n≈ −0.2438", "δ₂[1]\n0", "δ[2]\n≈ −0.4875"),
        "deltas": ("δ₁[1]", "δ₂[1]", "δ[2]"),
        "parallel": ("p₁", "p₂", "p"),
        "sigmoid": ("h₁", "h₂", "p"),
        "relu": ("h₁[1]", "h₂[1]", "p"),
        "parameters": ("h₁[1]", "h₂[1]", "p"),
    }[view]

    def parameter(index, x, y, side):
        label = names[index]
        if values:
            number = gradients[index] if back else weights[index]
            label += (" ≈ " if back and number != "0" else " = ") + number
        g.tap(x, y, label, side, back, 19 if back and values else 23, distance=46 if index < 6 else 58)

    inputs = ("x₁\n1.0", "x₂\n0.5", "1") if values else ("x₁", "x₂", "1")
    if not parallel:
        for i, label in enumerate(inputs):
            g.node(64, 110+190*i, label, size=24)
    for j, target in enumerate((148, 357)):
        color = ORANGE if j else BLUE
        for i, label in enumerate(inputs):
            if parallel:
                y = 83 + j*298 + i*78
                g.node(64, y, label, r=33, size=24)
                before = f"M{94 if i==2 else 99} {y}H194"
                side = -1
            else:
                source = 110 + i*190
                side = 2*j-1
                y = source + 28*side
                before = f"M{92 if i==2 else 105} {source+side*10}Q155 {y} 194 {y}"
            end = target + (i-1)*36
            edge = 482 if i == 1 else 492
            # Keep the initial segment level until it clears the derivative label.
            after = f"M222 {y}C388 {y} 371 {end} {edge} {end}"
            g.wire(before, after, back, color=color)
            parameter(3*j+i, 208, y, side)
        g.node(550, target, labels[j], HIDDEN, 66, 20 if "\n" in labels[j] else 30, RED if back else INK)
    g.node(550, 518, "1")
    for i, (y, left, end, side) in enumerate(((148,618,252,-1),(357,618,300,-1),(518,580,348,1))):
        g.wire(f"M{left} {y}H727", f"M755 {y}Q840 {y} {915 if i!=1 else 900} {end}",
               back, propagate=back and i!=2)
        parameter(6+i, 741, y, side)
        if back and i < 2:
            g.text(674, y-19, ("∂ℓ/∂h₁[1]", "∂ℓ/∂h₂[1]")[i], 19, RED)
            if values:
                g.text(674, y+21, ("≈ −0.2438", "≈ 0.1463")[i], 19, RED)
    g.node(977, 300, labels[2], OUTPUT, 75, 20 if "\n" in labels[2] else 30, RED if back else INK)
    if not parallel:
        g.text(550, 28, "Hidden · σ" if view == "sigmoid" else "Hidden · ReLU", 24)
    g.text(963, 28, "Output · σ", 24)
    if back or view == "values":
        g.box(977, 108, "Loss ℓ")
        g.text(865, 55, "y", 22)
        g.path("M865 70V108H913")
        g.path("M977 143V222", RED if back else BLUE, "end" if back else "start")
        g.text(958, 178, "∂ℓ/∂p" if back else "p", 22, RED if back else INK, "end")
    g.save(view)


def branch():
    """Expand the second output connection to distinguish its two derivatives."""
    g = Diagram(1000, 280)
    g.text(467, 24, "∂ℓ/∂w₂[2] = h₂[1] × δ[2] = 0", 24, RED)
    g.path("M467 125V48", RED)
    g.text(489, 91, "w₂[2] = −0.3", 22, GREEN, "start")
    g.box(845, 140, "δ[2] ≈ −0.4875", 241, OUTPUT)
    g.path("M723 140H482", RED)
    g.parts.append('<circle cx="467" cy="140" r="13" fill="white" stroke="#123ba2" stroke-width="2"/>')
    g.text(467, 140, "×", 22, BLUE)
    g.path("M452 140H197", RED)
    g.text(324, 112, "∂ℓ/∂h₂[1] ≈ 0.1463", 23, RED)
    g.text(324, 169, "h₂[1] = 0", 22, INK)
    g.box(118, 140, "ReLU", 152, HIDDEN)
    g.text(118, 86, "z₂[1] = −0.1", 22)
    g.path("M118 176V220", RED)
    g.text(118, 248, "δ₂[1] = 0", 24, RED)
    g.text(146, 202, "× ReLU′(z₂[1])", 21, RED, "start")
    g.save("branch")


def paths():
    g = Diagram(1040, 353)
    for y, side, color, middle, first, last in (
        (90, -1, BLUE, "h₁", "w₁₁[2]", "w₁[3]"),
        (263, 1, ORANGE, "h₂", "w₂₁[2]", "w₂[3]"),
    ):
        g.wire(f"M103 {176+side*28}Q167 {y} 219 {y}", f"M247 {y}H374", color=color)
        g.tap(233, y, first, side)
        g.node(418, y, middle+"[2]", HIDDEN)
        g.wire(f"M462 {y}H577", f"M605 {y}Q682 {y} 743 {176+side*28}", color=color)
        g.tap(591, y, last, side)
    for x, name in ((70,"Layer 1"),(418,"Layer 2"),(776,"Layer 3")):
        g.text(x, 32, name, 22)
    g.node(70, 176, "h₁[1]", HIDDEN)
    g.node(776, 176, "p", OUTPUT)
    g.path("M820 176H902")
    g.box(966, 176, "Loss ℓ")
    g.save("paths")


def layers(name, activations, *, backward=False, shapes=()):
    """Vector view. A packed W already includes its bias column."""
    mnist = name in ("mnist", "mnist-backward")
    loss = not shapes and name != "matrix"
    # Reserve the same margin below the last box or bias as above the headings.
    bottom = 152 if shapes else 190
    g = Diagram((175 if loss else 110)+320*len(activations), bottom+16)
    g.box(66, 119, "784" if mnist else "Input", 115, INPUT)
    for k, activation in enumerate(activations, 1):
        x = 320*k-124
        output = k == len(activations)
        start = 125 if k == 1 else x-104
        end = x+94 if shapes else x+43
        g.wire(f"M{start} 119H{x-14}", f"M{x+14} 119H{end}", backward, backward and k>1)
        label = shapes[k-1] if shapes else f"W[{k}]"
        g.tap(x, 119, label, -1, backward, 22)
        if not shapes:
            bias = "b" if output and not mnist else "𝕓"
            g.tap(x+56, 119, f"{bias}[{k}]", 1, backward, 22, op="+")
            g.path(f"M{x+69} 119H{x+94}", RED if backward else BLUE, "start" if backward else "end")
        g.box(x+155, 119, f"δ[{k}]" if backward else activation, 118, OUTPUT if output else HIDDEN)
        if backward and k > 1:
            g.text(x-60, 149, f"∂ℓ/∂𝕙[{k-1}]", 19, RED)
        heading = ("128", "10")[k-1] if mnist else f"Layer {k}"
        g.text(x+155, 34, heading, 20)
    if loss:
        g.text(x+256, 119, "ℓ", 27)
        g.path(f"M{x+242} 119H{x+216}", RED if backward else BLUE, "end" if backward else "start")
    g.save(name)


def structure(deep):
    """Compare layer connectivity without drawing individual parameters."""
    g = Diagram(980, 352) if deep else Diagram(540, 440)
    if deep:
        columns = [
            (85, [(120, "x₁"), (273, "x₂")]),
            (350, [(120, "h₁[1]"), (273, "h₂[1]")]),
            (620, [(120, "h₁[2]"), (273, "h₂[2]")]),
            (895, [(196, "p")]),
        ]
        for (x, _), heading in zip(columns, ("Input", "Layer 1 · ReLU", "Layer 2 · ReLU", "Layer 3 · σ")):
            g.text(x, 30, heading, 24, ORANGE if x == 620 else INK)
    else:
        columns = [
            (56, [(74, "x₁"), (214, "x₂"), (358, "1")]),
            (270, [(52, ""), (160, ""), (268, ""), (376, "1")]),
            (484, [(214, "p")]),
        ]
    for k, (x, nodes) in enumerate(columns):
        fill = INPUT if k == 0 else OUTPUT if k == len(columns)-1 else HIDDEN
        for y, label in nodes:
            g.node(x, y, label, fill, r=44 if deep else 39)
        if k:
            source, inputs = columns[k-1]
            for sy, src in inputs:
                for y, label in nodes:
                    if label != "1":
                        dx, dy = x-source, y-sy
                        length = (dx*dx + dy*dy)**0.5
                        start = (30 if src == "1" else 46 if deep else 41) / length
                        stop = (46 if deep else 41) / length
                        g.path(f"M{source+start*dx:.1f} {sy+start*dy:.1f}L{x-stop*dx:.1f} {y-stop*dy:.1f}",
                               ORANGE if deep and k == 2 else BLUE)
    g.save("three-layers" if deep else "connected")


def summary():
    """As in the two-layer views, an arrow carries the gradient of the value it
    leads back to, and the hidden δ multiplies it by the ReLU derivative."""
    g = Diagram(1050, 290)
    for y, depth, delta in ((69, "1 layer", "δ"), (199, "2 layers", "δ[2]")):
        g.text(80, y, depth)
        g.box(930, y, "Loss ℓ")
        g.node(680, y, delta, OUTPUT, 45)
        g.path(f"M866 {y}H728", RED)
        g.text(797, y-25, "∂ℓ/∂p", 21, RED)
        g.text(680, y+57, "Output", 18)
    g.node(210, 199, "δ[1]", HIDDEN, 45)
    g.text(210, 256, "Hidden", 18)
    g.path("M633 199H332", RED)
    g.text(482, 171, "∂ℓ/∂𝕙[1] = (W[2])ᵀ δ[2]", 21, RED)
    # The ReLU derivative comes from Forward's z, so it enters in Forward's colour.
    # A dot in the junction circle makes ⊙, as the × and + junctions are circled operators.
    g.parts.append(f'<circle cx="318" cy="199" r="11" fill="white" stroke="{BLUE}" stroke-width="2"/>')
    g.parts.append(f'<circle cx="318" cy="199" r="2.6" fill="{BLUE}"/>')
    g.path("M318 239V212")
    g.text(318, 257, "[𝕫[1] > 0]", 21)
    g.path("M305 199H258", RED)
    g.save("backprop")


def depth():
    g = Diagram(1040, 132)
    g.box(78, 77, "Input", 136, INPUT)
    for x, heading in ((280, "Layer 1"), (512, "Layer 2"), (858, "Output")):
        g.text(x, 19, heading, 21)
        g.box(x, 77, "σ" if heading == "Output" else "ReLU", 138, OUTPUT if heading == "Output" else HIDDEN)
    g.text(684, 77, "…", 36)
    g.text(1010, 77, "p", 27)
    for start, end in ((148,209), (351,441), (583,656), (711,787), (929,988)):
        g.path(f"M{start} 77H{end}")
    g.save("depth")


if __name__ == "__main__":
    for view in ("components", "neuron", "single", "forward", "backward"):
        neuron(view)
    for view in ("parallel", "sigmoid", "relu", "parameters", "values", "deltas", "gradients"):
        two_layers(view)
    structure(False)
    structure(True)
    summary()
    depth()
    paths()
    branch()
    layers("matrix", ("ReLU", "σ"))
    layers("deep", ("ReLU", "ReLU", "σ"))
    layers("deep-backward", ("ReLU", "ReLU", "σ"), backward=True)
    layers("mnist", ("ReLU", "softmax"))
    layers("mnist-backward", ("ReLU", "softmax"), backward=True)
    layers("packed", ("ReLU", "ReLU", "σ"), shapes=("W  4 × 3", "W  4 × 5", "W  1 × 5"))
