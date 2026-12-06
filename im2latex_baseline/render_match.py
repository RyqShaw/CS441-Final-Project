"""Match formulas that render as the same math.

The comparison does not render pixels. It rewrites spellings that render as the
same formula: command aliases, optional one-token braces, subscript/superscript
order, {a \\over b} versus \\frac, primes, font switches, spacing, \\mbox versus
\\mathrm, \\dots versus \\ldots, a display-style \\limits, a bare % comment, and
a row break immediately before \\end. \\left and \\right stay, because dropping
them sometimes changes the delimiter size. ^{10} is not rewritten to ^10.
"""

from __future__ import annotations

from im2latex_baseline.vocab import content_tokens, tokenize_latex

GLYPH_ALIASES = {
    r"\rightarrow": r"\to",
    r"\leftarrow": r"\gets",
    r"\leq": r"\le",
    r"\geq": r"\ge",
    r"\neq": r"\ne",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
    r"\vert": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\Vert": r"\|",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\dots": r"\ldots",
    r"\dag": r"\dagger",
    r"\ddag": r"\ddagger",
    "*": r"\ast",
}
# In display style these operators already place scripts above and below.
DISPLAY_LIMITS = {
    r"\sum",
    r"\prod",
    r"\coprod",
    r"\bigcap",
    r"\bigcup",
    r"\bigwedge",
    r"\bigvee",
    r"\bigoplus",
    r"\bigotimes",
    r"\bigodot",
    r"\bigsqcup",
    r"\biguplus",
}
FONT_SWITCHES = {
    r"\cal": r"\mathcal",
    r"\bf": r"\mathbf",
    r"\rm": r"\mathrm",
    r"\it": r"\mathit",
    r"\tt": r"\mathtt",
    r"\sf": r"\mathsf",
}
FONT_COMMANDS = {
    r"\mathcal",
    r"\mathbf",
    r"\mathrm",
    r"\mathit",
    r"\mathtt",
    r"\mathsf",
    r"\mathbb",
    r"\mathfrak",
    r"\boldsymbol",
    r"\pmb",
}
ACCENTS = {
    r"\hat",
    r"\widehat",
    r"\tilde",
    r"\widetilde",
    r"\bar",
    r"\overline",
    r"\dot",
    r"\ddot",
    r"\dddot",
    r"\vec",
    r"\check",
    r"\breve",
    r"\acute",
    r"\grave",
    r"\mathring",
    r"\underline",
    r"\overleftarrow",
    r"\overrightarrow",
    r"\overbrace",
    r"\underbrace",
}
TWO_ARGUMENT = {
    r"\frac",
    r"\tfrac",
    r"\dfrac",
    r"\binom",
    r"\tbinom",
    r"\dbinom",
    r"\stackrel",
    r"\overset",
    r"\underset",
}
TWO_ARGUMENT_ALIAS = {
    r"\dfrac": r"\frac",
    r"\dbinom": r"\binom",
    r"\tbinom": r"\binom",
}
SIMPLE_SPACING = {
    "~",
    r"\,",
    r"\!",
    r"\;",
    r"\:",
    r"\ ",
    r"\>",
    r"\quad",
    r"\qquad",
    r"\nonumber",
    r"\notag",
    r"\allowbreak",
    r"\linebreak",
    r"\thinspace",
    r"\negthinspace",
    r"\medspace",
    r"\thickspace",
    r"\enspace",
    r"\smallskip",
    r"\medskip",
    r"\bigskip",
}
DIMENSION_COMMANDS = {r"\hskip", r"\hspace", r"\kern", r"\mkern", r"\mskip", r"\vskip", r"\vspace"}
DIMENSION_UNITS = {"pt", "em", "mu", "cm", "mm", "ex", "pc", "in", "bp", "dd", "cc", "sp", "fil", "fill", "filll"}
TEXT_BOX = {r"\mbox", r"\hbox", r"\text", r"\textrm"}

DEFINITION = (
    "Render match compares a canonical form of the math, not pixel overlap. "
    "The form equates aliases, optional one-token braces, subscript and superscript "
    "order, \\over and \\frac, primes, font switches, spacing commands, \\mbox and "
    "\\mathrm, \\dots and \\ldots, display-style \\limits, a bare % comment, and a "
    "row break immediately before \\end. It keeps \\left and \\right, and it keeps "
    "^{10} distinct from ^10."
)


def render_equivalent(reference: str, prediction: str) -> bool:
    return render_key(reference) == render_key(prediction)


def render_key(formula: str) -> tuple:
    tokens = [GLYPH_ALIASES.get(token, token) for token in content_tokens(tokenize_latex(formula))]
    tokens = [token for token in tokens if token != "%"]
    tokens = _expand_primes(tokens)
    tokens = _drop_spacing(tokens)
    tokens = _drop_display_limits(tokens)
    tokens = _drop_row_break_before_end(tokens)
    tokens = _convert_over(tokens)
    items, _index = _parse_items(tokens, 0, len(tokens))
    return tuple(items)


def _drop_display_limits(tokens: list[str]) -> list[str]:
    """Drop \\limits after a display operator. \\int\\limits stays, because it moves the limits."""
    output: list[str] = []
    for token in tokens:
        if token == r"\limits" and output and output[-1] in DISPLAY_LIMITS:
            continue
        output.append(token)
    return output


def _drop_row_break_before_end(tokens: list[str]) -> list[str]:
    """A \\\\ immediately before \\end does not add a visible row."""
    output: list[str] = []
    for index, token in enumerate(tokens):
        if token == r"\\" and index + 1 < len(tokens) and tokens[index + 1] == r"\end":
            continue
        output.append(token)
    return output


def _expand_primes(tokens: list[str]) -> list[str]:
    output: list[str] = []
    for token in tokens:
        if token == "'":
            output.extend(("^", r"\prime"))
        else:
            output.append(token)
    return output


def _match_brace(tokens: list[str], start: int) -> int | None:
    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index] == "{":
            depth += 1
        elif tokens[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _drop_spacing(tokens: list[str]) -> list[str]:
    output: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in DIMENSION_COMMANDS:
            index = _skip_dimension(tokens, index + 1)
            continue
        if token in SIMPLE_SPACING:
            index += 1
            continue
        output.append(token)
        index += 1
    return output


def _skip_dimension(tokens: list[str], index: int) -> int:
    if index < len(tokens) and tokens[index] == "{":
        end = _match_brace(tokens, index)
        return len(tokens) if end is None else end + 1
    if index < len(tokens) and tokens[index] in "+-":
        index += 1
    while index < len(tokens) and (tokens[index].isdigit() or tokens[index] == "."):
        index += 1
    letters: list[str] = []
    cursor = index
    while cursor < len(tokens) and len(tokens[cursor]) == 1 and tokens[cursor].isalpha():
        letters.append(tokens[cursor])
        if "".join(letters) in DIMENSION_UNITS:
            return cursor + 1
        cursor += 1
    return index


def _convert_over(tokens: list[str]) -> list[str]:
    def rewrite(seq: list[str]) -> list[str]:
        parts: list[list[str]] = [[]]
        index = 0
        while index < len(seq):
            if seq[index] == "{":
                end = _match_brace(seq, index)
                if end is None:
                    parts[-1].append(seq[index])
                    index += 1
                    continue
                parts[-1].append("{")
                parts[-1].extend(rewrite(seq[index + 1 : end]))
                parts[-1].append("}")
                index = end + 1
                continue
            if seq[index] == r"\over":
                parts.append([])
                index += 1
                continue
            parts[-1].append(seq[index])
            index += 1
        if len(parts) != 2:
            output: list[str] = []
            for part_index, part in enumerate(parts):
                if part_index:
                    output.append(r"\over")
                output.extend(part)
            return output
        numerator, denominator = parts
        return [r"\frac", "{", *numerator, "}", "{", *denominator, "}"]

    return rewrite(tokens)


def _parse_items(tokens: list[str], start: int, end: int) -> tuple[list, int]:
    items: list = []
    index = start
    while index < end:
        if tokens[index] in ("}", r"\right"):
            break
        if tokens[index] in FONT_SWITCHES:
            command = FONT_SWITCHES[tokens[index]]
            rest, index = _parse_items(tokens, index + 1, end)
            items.append(("font", command, tuple(rest)))
            break
        piece, new_index = _parse_scripted(tokens, index, end)
        if new_index <= index:
            items.append(("t", tokens[index]))
            index += 1
            continue
        index = new_index
        items = _merge_piece(items, piece)
    return items, index


def _merge_piece(items: list, piece) -> list:
    if piece == ("empty",):
        return items
    if isinstance(piece, tuple) and piece and piece[0] == "scripts_only":
        _sub, sup = piece[1], piece[2]
        if items:
            items[-1] = _apply_scripts(items[-1], _sub, sup)
        else:
            items.append(("subsup", ("empty",), _sub, sup))
        return items
    items.append(piece)
    return items


def _only_primes(atom) -> bool:
    return bool(atom) and all(item == ("t", r"\prime") for item in atom)


def _apply_scripts(node, sub, sup):
    if node == ("empty",):
        return ("scripts_only", sub, sup)
    if isinstance(node, tuple) and node and node[0] == "group" and len(node[1]) == 1:
        return _apply_scripts(node[1][0], sub, sup)
    if isinstance(node, tuple) and node and node[0] == "subsup":
        nucleus, old_sub, old_sup = node[1], node[2], node[3]
        if old_sup is not None and sup is not None and (_only_primes(old_sup) or _only_primes(sup)):
            sup = tuple(old_sup) + tuple(sup)
            old_sup = None
        if old_sub is not None and sub is not None and (_only_primes(old_sub) or _only_primes(sub)):
            sub = tuple(old_sub) + tuple(sub)
            old_sub = None
        if old_sup is not None and sup is not None:
            nucleus = ("subsup", nucleus, old_sub, old_sup)
            old_sub, old_sup = None, None
        if old_sub is not None and sub is not None:
            nucleus = ("subsup", nucleus, old_sub, old_sup)
            old_sub, old_sup = None, None
        return (
            "subsup",
            nucleus,
            old_sub if old_sub is not None else sub,
            old_sup if old_sup is not None else sup,
        )
    if sub is None and sup is None:
        return node
    return ("subsup", node, sub, sup)


def _parse_scripted(tokens: list[str], start: int, end: int):
    node, index = _parse_nucleus(tokens, start, end)
    if node is None:
        return None, start
    sub = None
    sup = None
    while index < end and tokens[index] in "^_":
        kind = tokens[index]
        atom, index = _parse_atom_items(tokens, index + 1, end)
        if kind == "_" and sub is None:
            sub = tuple(atom)
        elif kind == "^" and sup is None:
            sup = tuple(atom)
        elif kind == "^":
            node = _apply_scripts(node, sub, sup)
            sub, sup = None, tuple(atom)
        else:
            node = _apply_scripts(node, sub, sup)
            sub, sup = tuple(atom), None
    if sub is None and sup is None:
        return node, index
    return _apply_scripts(node, sub, sup), index


def _parse_atom_items(tokens: list[str], start: int, end: int):
    if start >= end or tokens[start] in {"^", "_", "}", r"\right"}:
        return [], start
    if tokens[start] == "{":
        return _parse_group(tokens, start, end)
    node, index = _parse_nucleus(tokens, start, end)
    if node is None or node == ("empty",):
        return [], index
    return [node], index


def _parse_group(tokens: list[str], start: int, end: int):
    closing = _match_brace(tokens, start)
    inner_end = end if closing is None else closing
    items, _index = _parse_items(tokens, start + 1, inner_end)
    return items, end if closing is None else closing + 1


def _parse_nucleus(tokens: list[str], start: int, end: int):
    if start >= end:
        return None, start
    token = tokens[start]
    if token in {"^", "_", "}", r"\right"}:
        return None, start
    if token == "{":
        items, index = _parse_group(tokens, start, end)
        if not items:
            return ("empty",), index
        if len(items) == 1:
            return items[0], index
        return ("group", tuple(items)), index
    if token in TWO_ARGUMENT:
        command = TWO_ARGUMENT_ALIAS.get(token, token)
        numerator, index = _parse_atom_items(tokens, start + 1, end)
        denominator, index = _parse_atom_items(tokens, index, end)
        return ("op2", command, tuple(numerator), tuple(denominator)), index
    if token == r"\sqrt":
        index = start + 1
        degree = None
        if index < end and tokens[index] == "[":
            degree_tokens: list[str] = []
            index += 1
            while index < end and tokens[index] != "]":
                degree_tokens.append(tokens[index])
                index += 1
            if index < end and tokens[index] == "]":
                index += 1
            degree, _degree_end = _parse_items(degree_tokens, 0, len(degree_tokens))
        body, index = _parse_atom_items(tokens, index, end)
        return ("sqrt", None if degree is None else tuple(degree), tuple(body)), index
    if token in ACCENTS:
        body, index = _parse_atom_items(tokens, start + 1, end)
        return ("accent", token, tuple(body)), index
    if token in FONT_COMMANDS:
        body, index = _parse_atom_items(tokens, start + 1, end)
        return ("font", token, tuple(body)), index
    if token in TEXT_BOX:
        body, index = _parse_atom_items(tokens, start + 1, end)
        if len(body) == 1 and body[0][0] == "font" and body[0][1] == r"\mathrm":
            return body[0], index
        return ("font", r"\mathrm", tuple(body)), index
    if token == r"\left":
        index = start + 1
        left = tokens[index] if index < end else ""
        if index < end:
            index += 1
        body, index = _parse_items(tokens, index, end)
        right = ""
        if index < end and tokens[index] == r"\right":
            index += 1
            if index < end:
                right = tokens[index]
                index += 1
        return ("left", left, tuple(body), right), index
    if token == r"\begin":
        return _parse_environment(tokens, start, end)
    if token in FONT_SWITCHES:
        command = FONT_SWITCHES[token]
        rest, index = _parse_items(tokens, start + 1, end)
        return ("font", command, tuple(rest)), index
    return ("t", token), start + 1


def _parse_environment(tokens: list[str], start: int, end: int):
    index = start + 1
    if index < end and tokens[index] == "{":
        closing = _match_brace(tokens, index)
        index = end if closing is None else closing + 1
    depth = 1
    while index < end and depth:
        if tokens[index] == r"\begin":
            depth += 1
        elif tokens[index] == r"\end":
            depth -= 1
        index += 1
        if depth == 0 and index < end and tokens[index] == "{":
            closing = _match_brace(tokens, index)
            index = end if closing is None else closing + 1
            break
    return ("raw", tuple(tokens[start:index])), index


def self_check() -> None:
    same = (
        (r"S_{\alpha \beta }(\theta )\equiv S_{\alpha \beta }^{\alpha \beta }(\theta )", r"S_{\alpha\beta}(\theta)\equiv S^{\alpha\beta}_{\alpha\beta}(\theta)"),
        (r"L_{g.f.}^-=0 \ , \qquad L_{g.f.}^+=e^+_+(\phi, \eta) d\theta^+ \ .", r"L_{g.f.}^-=0 \ , \qquad L_{g.f.}^+=e_+^+(\phi,\eta)d\theta^+ \ ."),
        (r"\lambda\eta(\eta-nc_1)=2N_{\rm gen}=6", r"\lambda \eta (\eta -nc_{1})=2N_{{\rm gen}}=6"),
        (r"q_{i}^{0}\geq 0\,\,\forall i \mathbf{M} \mathcal{M}", r"q_i^0\ge 0\ \forall i {\bf M} {\cal M}"),
        (r"\varphi^\nu_\alpha{\partial {x^{\mu -}}\over \partial {x^{\nu -}_h}}= u^{+a} E^{\mu b}_{\alpha a}u^-_b", r"\varphi_\alpha^\nu \frac{\partial x^{\mu-}}{\partial x_h^{\nu-}}=u^{+a}E_{\alpha a}^{\mu b}u_b^-"),
        (r"-\mu { \partial \over \partial \mu }", r"-\mu\frac{\partial}{\partial\mu}"),
        (r"\gamma^{\mu}\partial_{\mu}\tilde{\psi}", r"\gamma^\mu\partial_\mu\tilde\psi"),
        (r"\frac{{\cal H}}{m_{op}}", r"\frac{\cal H}{m_{op}}"),
        (r"(\phi^\alpha -terms)~.", r"(\phi^\alpha-terms)\ ."),
        (r"\Gamma^{abc,r}_{\nu}(\Gamma^{ir})^{abc}_{\mu \nu}", r"\Gamma_{\nu}^{abc,r}(\Gamma^{ir})_{\mu\nu}^{abc}"),
        (r"{C^\alpha}_{\mu\beta} e_\mu", r"C^{\alpha}{}_{\mu\beta} e_{\mu}"),
        (r"\alpha^2 = { Q_c^2 \over a }", r"\alpha^2 = \frac{Q_c^2}{a}"),
        (r"\int_{\mathcal M} R + 2 \int_{{\mathcal B}} K", r"\int_{\cal M}R+2\int_{\cal B}K"),
        (r"M^4_{\rm GUT}", r"M_{\rm GUT}^4"),
        (r"{E_\mu}^\nu=\delta_\mu^\nu-\hat A^A_\mu", r"E_\mu{}^\nu=\delta^\nu_\mu-\hat{A}^A_\mu"),
        (r"H = {2Mp_r\over r}\,, \qquad D = {1\over2}rp_r", r"H=\frac{2Mp_r}{r}\,,\qquad D=\frac{1}{2}rp_r"),
        (r"d^{2\ell}\!x\,\exp(ip.x)", r"d^{2\ell}x \exp(ip.x)"),
        (r"\frac 1\pi", r"\frac{1}{\pi}"),
        (r"\omega^{ab}_\mu +\mbox{i}", r"\omega_\mu^{ab} + {\rm i}"),
        (r"{i\over\sqrt2} e^{\mp4i\rho}", r"\frac{i}{\sqrt{2}} e^{\mp 4i\rho}"),
        (r"J_1 = {i\over 2}", r"J_1=\frac{i}{2}"),
        (r"\delta B \hskip 10pt \delta \bar B", r"\delta B \quad \delta \bar B"),
        (r"A(f,g^{\prime })=U^{*}", r"A(f,g')=U^*"),
        (r"\nabla_i~.\nonumber", r"\nabla_i\ ."),
        (r"\zeta^{\prime}", r"\zeta'"),
        (r"V'(\phi)", r"V^{\prime}(\phi)"),
        (r"\gamma_s = 1~.", r"\gamma_s=1\ ."),
        (r"G_{-}^{1} \rightarrow \Phi_{i}^{1}", r"G^1_- \to \Phi^1_i"),
        (r"{\frac{a}{b}}", r"\frac{a}{b}"),
        (r"x^{2}", r"x^2"),
        (r"a \ldots b", r"a \dots b"),
        (r"a * b", r"a \ast b"),
        (r"A^\dag", r"A^\dagger"),
        (r"\sum\limits_{i=1}^{n}", r"\sum_{i=1}^{n}"),
        (r"\prod\limits_{r=1}^{n} W", r"\prod_{r=1}^{n} W"),
        (r"%\mu^2 \partial_k E_k", r"\mu^2 \partial_k E_k"),
        (r"D \bar D%", r"D \bar D"),
        (r"\begin{array}{c} n \\ n \\ \end{array}", r"\begin{array}{c} n \\ n \end{array}"),
        (r"\mbox{Im}", r"\mathrm{Im}"),
        (r"-\mbox{\rm i}", r"-{\rm i}"),
        (r"\hbox{c}", r"\mathrm{c}"),
    )
    different = (
        (r"x^2", r"x_2"),
        (r"x^{10}", r"x^10"),
        (r"{ab}^c", r"ab^c"),
        (r"\left( \frac{a}{b} \right)", r"( \frac{a}{b} )"),
        (r"\left[ \gamma ^\mu \right] \psi", r"[\gamma^\mu]\,\psi"),
        (r"\int\limits_{0}^{1}", r"\int_{0}^{1}"),
        (r"\sum\nolimits_{i=1}^{n}", r"\sum_{i=1}^{n}"),
        (r"E_{w'}", r"E_w'"),
        (r"\alpha'", r"\alpha"),
        (r"\sigma_{\mathrm{c}}", r"\sigma_{c}"),
        (r"Hubble", r"Hubbble"),
        (r"100\%", r"100"),
    )
    for reference, prediction in same:
        assert render_equivalent(reference, prediction), (reference, prediction, render_key(reference), render_key(prediction))
    for reference, prediction in different:
        assert not render_equivalent(reference, prediction), (reference, prediction)
    print("self-check ok")


if __name__ == "__main__":
    self_check()
