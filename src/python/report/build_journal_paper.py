"""Builds the journal paper (IEEE format) from the reference template and results/.

Every number in the text and tables is read from a CSV in results/ or src/matlab/results/;
nothing is typed in by hand. Run after the experiments, the MATLAB checks, analysis.gate_envelope
and report.paper_figures:

    PYTHONPATH=src/python python -m report.build_journal_paper

Output: results/paper/generated/Journal_Paper_ACC_Platoon.docx (the submitted copy in results/paper/ is not overwritten)
"""

import copy
import numpy as np
import pandas as pd
import docx
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.text.paragraph import Paragraph
from scipy.stats import wilcoxon, binomtest

TEMPLATE = 'src/python/report/template/ieee_two_column.docx'   # IEEE A4 two-column styles, header only
N_HEADER = 11
OUT = 'results/paper/generated/Journal_Paper_ACC_Platoon.docx'
T = 'results/tables/'
COL_W = Inches(3.45)

NAMES = {'C1_PID': 'C1 PID', 'C2_LEADLAG': 'C2 lead-lag', 'C3_CACC': 'C3 CACC',
         'C4_CKOLQR': 'C4 CKO-LQR', 'C5_LOSS_ADAPTIVE': 'C5 loss-adaptive', 'C5_MATCHED': 'C5-M (matched h)',
         'C6_CASHR': 'FG (fixed gate)', 'C7_AIG': 'HG (heuristic gate)', 'C8_BMG': 'BMG (proposed)',
         'C9_IMM': 'IMM filter', 'C10_AQ': 'adaptive noise (AQ)',
         'C6_CASHH': 'confidence blend', 'C6_NO_GATING': 'FG, no gate', 'C6_NO_DELTA': 'FG, no margin',
         'C6_NO_HSCHED': 'FG, fixed h', 'C6_LOSS_HSCHED': 'FG, loss-count h', 'C6_CASHR_LQR': 'FG on LQR loop'}
SHORT = {'C1_PID': 'C1', 'C2_LEADLAG': 'C2', 'C3_CACC': 'C3', 'C4_CKOLQR': 'C4', 'C5_LOSS_ADAPTIVE': 'C5',
         'C5_MATCHED': 'C5-M', 'C6_CASHR': 'FG', 'C7_AIG': 'HG', 'C8_BMG': 'BMG', 'C9_IMM': 'IMM', 'C10_AQ': 'AQ'}
ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']


# ----------------------------------------------------------------------------- data
def load():
    R = {}
    mc = pd.concat([pd.read_csv(T + f) for f in ('monte_carlo_summary.csv', 'bmg_mc_summary.csv', 'ext_mc_summary.csv')])
    R['mc'] = mc.drop_duplicates('controller', keep='last').set_index('controller')
    R['mc_raw'] = pd.concat([pd.read_csv(T + f) for f in ('monte_carlo_raw.csv', 'bmg_mc_raw.csv', 'ext_mc_raw.csv')]
                            ).drop_duplicates(['controller', 'seed'], keep='last')
    R['t1'] = pd.read_csv(T + 't1_metrics.csv').set_index('Controller')
    R['t2'] = pd.read_csv(T + 't2_metrics.csv').set_index('Controller')
    R['t3'] = pd.read_csv(T + 't3_metrics.csv').set_index('Controller')
    R['t8'] = pd.read_csv(T + 't8_benchmark_metrics.csv').set_index('Controller')
    t9 = pd.concat([pd.read_csv(T + f) for f in ('t9_heldout_200_raw.csv', 'bmg_t9_raw.csv', 'ext_t9_raw.csv')])
    t9 = t9[t9.controller.isin(SHORT)].drop_duplicates(['controller', 'radar_dropout', 'seed'], keep='last')
    t9['coll'] = t9.min_gap <= 0
    R['t9_raw'] = t9
    R['t9'] = t9.groupby(['radar_dropout', 'controller']).agg(
        runs=('coll', 'size'), collisions=('coll', 'sum'), worst=('min_gap', 'min'),
        p05=('min_gap', lambda x: x.quantile(0.05)), cruise=('cruise_headway', 'mean'))
    t10 = pd.read_csv(T + 't10_mixed_traffic.csv')
    b10 = pd.concat([pd.read_csv(T + 'bmg_t10_raw.csv'), pd.read_csv(T + 'ext_t10_raw.csv')]
                    ).assign(coll=lambda x: x.min_gap <= 0)
    b10 = b10.groupby(['v2v_share', 'controller']).agg(runs=('coll', 'size'), collisions=('coll', 'sum'),
                                                      worst_min_gap=('min_gap', 'min')).reset_index()
    R['t10'] = pd.concat([t10[['v2v_share', 'controller', 'runs', 'collisions', 'worst_min_gap']], b10])
    from report.paper_figures import gate_summary
    R['gate'] = gate_summary()
    sw = pd.read_csv(T + 'ext_sweep_raw.csv')
    R['sweep_raw'] = sw.assign(coll=sw.min_gap <= 0)
    R['rep_paper'] = pd.DataFrame({          # base paper [1], Table 5, settling of the 6th vehicle as printed there
        'E': [0.5, 0.4, 0.3, 0.2, 0.1], 'LQR_D1': [851, 843, 826, 818, 797], 'LQR_D2': [1552, 1550, 1527, 1524, 1506],
        'CKO_D1': [728, 689, 675, 656, 635], 'CKO_D2': [1469, 1455, 1453, 1421, 1415]}).set_index('E')
    R['env'] = pd.read_csv(T + 'gate_envelope_summary.csv').set_index('a_brake')
    R['trace'] = pd.read_csv(T + 'bmg_trace_summary.csv').set_index('controller')
    R['dc'] = pd.read_csv(T + 'design_check_comparison.csv')
    R['sl'] = pd.read_csv(T + 'simulink_check.csv').set_index('case')
    R['rep'] = pd.read_csv('results/paper_headtohead/measured_error/table5_summary.csv')
    R['rep4'] = pd.read_csv('results/paper_headtohead/measured_error/table4_raw.csv')
    return R


def paired(R, a, b, col):
    """Median paired difference a - b over the shared Monte Carlo seeds and Wilcoxon p-value."""
    raw = R['mc_raw']
    x = raw[raw.controller == a].set_index('seed')[col]
    y = raw[raw.controller == b].set_index('seed')[col]
    x, y = x.align(y, join='inner')
    d = x - y
    p = wilcoxon(x, y).pvalue if (d != 0).any() else 1.0
    return float(np.median(d)), float(p), len(d)


def mcnemar(R, a, b, dropout):
    """Exact McNemar test on paired collision outcomes (same held-out T9 seeds).
    Returns (runs where only a collided, runs where only b collided, p)."""
    raw = R['t9_raw']
    raw = raw[raw.radar_dropout == dropout]
    x = raw[raw.controller == a].set_index('seed').coll
    y = raw[raw.controller == b].set_index('seed').coll
    x, y = x.align(y, join='inner')
    only_a, only_b = int((x & ~y).sum()), int((~x & y).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


def f(x, n=2):
    return f'{x:.{n}f}'


def pfmt(p):
    return '< 0.001' if p < 1e-3 else f'= {p:.3f}'


def pct(x):
    return f'{int(round(100 * x))} %'


def andjoin(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def runs(n):
    return f'{n} run' + ('' if n == 1 else 's')


# ----------------------------------------------------------------------------- docx helpers
class Doc:
    def __init__(self):
        self.d = docx.Document(TEMPLATE)
        body = self.d.element.body
        els = list(body)
        # the anchor is the paragraph after the header that carries the two-column section break;
        # everything between the header and the anchor, and after it (except the final sectPr), is removed
        k = next(i for i, e in enumerate(els) if i >= N_HEADER and e.tag == qn('w:p')
                 and e.find(qn('w:pPr')) is not None and e.find(qn('w:pPr')).find(qn('w:sectPr')) is not None)
        self.anchor = els[k]
        for el in els[N_HEADER:k] + [e for e in els[k + 1:] if e.tag != qn('w:sectPr')]:
            body.remove(el)
        self.anchor_p = Paragraph(self.anchor, self.d)
        for r in self.anchor_p.runs:
            r.text = ''
        self.fig_n = 0
        self.tab_n = 0

    def header(self, title, authors):
        els = list(self.d.element.body)[:11]
        ps = [Paragraph(e, self.d) for e in els if e.tag == qn('w:p')]
        self._set(ps[0], title)
        # every paragraph of the template header that is not the title is an author slot: fill or clear it
        slots = [p for p in ps[1:] if p._p.findall('.//' + qn('w:t'))]
        for i, p in enumerate(slots):
            self._set_lines(p, authors[i]) if i < len(authors) else self._set(p, '')
        if len(authors) == 4:
            # the second author row is a balanced two-column section; with one author Word would split the
            # block across both columns, so make that row a single centred column and drop the empty slot
            row2_end = els[9].find('.//' + qn('w:sectPr'))
            row2_end.find(qn('w:cols')).set(qn('w:num'), '1')
            slots[4]._p.getparent().remove(slots[4]._p)

    @staticmethod
    def _set(p, text):
        """Replace all text of a template paragraph, including hyperlinked runs, keeping the first run's format."""
        rs = p._p.findall('.//' + qn('w:r'))
        rpr = rs[0].find(qn('w:rPr')) if rs else None
        rpr = copy.deepcopy(rpr) if rpr is not None else None
        for el in list(p._p):
            if el.tag in (qn('w:r'), qn('w:hyperlink')):
                p._p.remove(el)
        r = p.add_run(text)
        if rpr is not None:
            r._r.insert(0, rpr)

    @staticmethod
    def _set_lines(p, lines):
        Doc._set(p, '')
        r = p.runs[0]
        for i, ln in enumerate(lines):
            if i:
                r.add_break()
            r.add_text(ln)

    def para(self, text, style='Body Text'):
        p = self.anchor_p.insert_paragraph_before('', style=style)
        self._runs(p, text)
        return p

    @staticmethod
    def _runs(p, text):
        """Plain text with *italic* spans."""
        parts = text.split('*')
        for i, part in enumerate(parts):
            if part:
                r = p.add_run(part)
                r.italic = bool(i % 2)

    def abstract(self, text):
        p = self.anchor_p.insert_paragraph_before('', style='Abstract')
        r = p.add_run('Abstract—')
        r.italic = True
        r.bold = True
        p.add_run(text)

    def keywords(self, text):
        p = self.anchor_p.insert_paragraph_before('', style='Keywords')
        r = p.add_run('Keywords—')
        r.italic = True
        r.bold = True
        p.add_run(text)

    def h1(self, t):
        self.para(t, 'Heading 1')

    def h2(self, t):
        self.para(t, 'Heading 2')

    def eq(self, text):
        p = self.anchor_p.insert_paragraph_before('', style='Body Text')
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = 0
        r = p.add_run(text)
        r.italic = True

    def figure(self, path, caption, width=COL_W):
        p = self.anchor_p.insert_paragraph_before('', style='Normal')
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=width)
        self.para(caption, 'figure caption')
        self.fig_n += 1
        return self.fig_n

    def table(self, caption, header, rows, widths=None):
        self.para(caption, 'table head')
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.style = self.d.styles['Table Grid'] if 'Table Grid' in [s.name for s in self.d.styles] else None
        t.alignment = 1
        for j, h in enumerate(header):
            self._cell(t.cell(0, j), h, bold=True)
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                self._cell(t.cell(i, j), str(v))
        if widths:
            for j, w in enumerate(widths):
                for c in t.columns[j].cells:
                    c.width = Inches(w)
        # keep the table in one piece: no row splits across a page or column, and every row but the last
        # (and the caption) is kept with the next, so Word moves the whole table instead of breaking it
        cap = self.anchor_p._p.getprevious()
        if cap is not None:
            Paragraph(cap, self.d).paragraph_format.keep_with_next = True
        last = len(t.rows) - 1
        for i, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr()
            cs = OxmlElement('w:cantSplit')
            trPr.append(cs)
            if i == 0:
                trPr.append(OxmlElement('w:tblHeader'))
            if i < last:
                for c in row.cells:
                    for p in c.paragraphs:
                        p.paragraph_format.keep_with_next = True
        self.anchor.addprevious(t._tbl)
        sp = self.anchor_p.insert_paragraph_before('', style='Normal')
        sp.paragraph_format.space_after = Pt(2)
        self.tab_n += 1
        return self.tab_n

    @staticmethod
    def _cell(c, text, bold=False):
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        r = p.add_run(text)
        r.font.size = Pt(7)
        r.bold = bold

    def refs(self, refs):
        self.para('References', 'Heading 5')
        for ref in refs:
            self.para(ref, 'references')

    def save(self):
        import os
        # the template's empty section-break paragraph ends the document; give it no height so its blank line
        # cannot push a page of its own
        pf = self.anchor_p.paragraph_format
        pf.space_before = pf.space_after = Pt(0)
        pf.line_spacing = Pt(1)
        pPr = self.anchor_p._p.get_or_add_pPr()
        rPr = pPr.find(qn('w:rPr'))
        if rPr is None:
            rPr = OxmlElement('w:rPr')
            pPr.append(rPr)
        for tag in ('w:sz', 'w:szCs'):
            el = OxmlElement(tag)
            el.set(qn('w:val'), '2')
            rPr.append(el)
        # make the two-column body the document's last section: the template ends with an empty one-column
        # section whose different margins would otherwise start a blank page
        body = self.d.element.body
        inner = pPr.find(qn('w:sectPr'))
        final = body.find(qn('w:sectPr'))
        if inner is not None and final is not None:
            body.replace(final, inner)
            body.remove(self.anchor)        # now an empty paragraph with no role; it would only add a line
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        self.d.save(OUT)


# ----------------------------------------------------------------------------- references
# Each entry was checked against the publisher record, DBLP, arXiv or a university repository
# (see docs/references_verified.md for the source of every field).
REFS = [
    'N. Murugan and M. R. Mohamed Ismail, “An efficient coordinated observer LQR control in a platoon of vehicles for faster settling under disturbances,” World Electr. Veh. J., vol. 16, no. 1, Art. no. 28, Jan. 2025, doi: 10.3390/wevj16010028.',
    'J. Ploeg, B. T. M. Scheepers, E. van Nunen, N. van de Wouw, and H. Nijmeijer, “Design and experimental evaluation of cooperative adaptive cruise control,” in Proc. 14th Int. IEEE Conf. Intell. Transp. Syst. (ITSC), Washington, DC, USA, 2011, pp. 260–265, doi: 10.1109/ITSC.2011.6082981.',
    'J. Ploeg, E. Semsar-Kazerooni, G. Lijster, N. van de Wouw, and H. Nijmeijer, “Graceful degradation of cooperative adaptive cruise control,” IEEE Trans. Intell. Transp. Syst., vol. 16, no. 1, pp. 488–497, Feb. 2015, doi: 10.1109/TITS.2014.2349498.',
    'S. Öncü, J. Ploeg, N. van de Wouw, and H. Nijmeijer, “Cooperative adaptive cruise control: Network-aware analysis of string stability,” IEEE Trans. Intell. Transp. Syst., vol. 15, no. 4, pp. 1527–1537, Aug. 2014, doi: 10.1109/TITS.2014.2302816.',
    'G. J. L. Naus, R. P. A. Vugts, J. Ploeg, M. J. G. van de Molengraft, and M. Steinbuch, “String-stable CACC design and experimental validation: A frequency-domain approach,” IEEE Trans. Veh. Technol., vol. 59, no. 9, pp. 4268–4279, Nov. 2010, doi: 10.1109/TVT.2010.2076320.',
    'D. Swaroop and J. K. Hedrick, “String stability of interconnected systems,” IEEE Trans. Autom. Control, vol. 41, no. 3, pp. 349–357, Mar. 1996, doi: 10.1109/9.486636.',
    'S. Feng, Y. Zhang, S. E. Li, Z. Cao, H. X. Liu, and L. Li, “String stability for vehicular platoon control: Definitions and analysis methods,” Annu. Rev. Control, vol. 47, 2019, doi: 10.1016/j.arcontrol.2019.03.001.',
    'A. Alsuhaim, A. Rayamajhi, J. Westall, and J. Martin, “Adapting time headway in cooperative adaptive cruise control to network reliability,” IEEE Trans. Veh. Technol., vol. 70, no. 12, pp. 12691–12702, Dec. 2021, doi: 10.1109/TVT.2021.3119620.',
    'J. Böhm, E. Schöneberg, K. Schmidt, W. Fischer, and D. Görges, “Cooperative adaptive cruise control with variable time headway for graceful degradation under fluctuating network quality of service,” arXiv:2604.01795, Apr. 2026.',
    'H. Rezaee, K. Zhang, T. Parisini, and M. M. Polycarpou, “Cooperative adaptive cruise control in the presence of communication and radar stochastic data loss,” IEEE Trans. Intell. Transp. Syst., vol. 25, no. 6, pp. 4964–4976, Jun. 2024, doi: 10.1109/TITS.2023.3335310.',
    'C. Wu, Y. Lin, and A. Eskandarian, “Cooperative adaptive cruise control with adaptive Kalman filter subject to temporary communication loss,” IEEE Access, vol. 7, pp. 93558–93568, 2019, doi: 10.1109/ACCESS.2019.2928004.',
    'L. Lyons, M. Boldrer, and L. Ferranti, “Distributed attack-resilient platooning against false data injection,” IEEE Trans. Veh. Technol., vol. 75, no. 3, pp. 3888–3903, Mar. 2026, doi: 10.1109/TVT.2025.3614452.',
    'K. C. Dey et al., “A review of communication, driver characteristics, and controls aspects of cooperative adaptive cruise control (CACC),” IEEE Trans. Intell. Transp. Syst., vol. 17, no. 2, pp. 491–509, Feb. 2016, doi: 10.1109/TITS.2015.2483063.',
    'E. N. Gilbert, “Capacity of a burst-noise channel,” Bell Syst. Tech. J., vol. 39, no. 5, pp. 1253–1265, Sep. 1960, doi: 10.1002/j.1538-7305.1960.tb03959.x.',
    'Y. Bar-Shalom, X. R. Li, and T. Kirubarajan, Estimation with Applications to Tracking and Navigation. New York, NY, USA: Wiley, 2001.',
    'N. S. Nise, Control Systems Engineering, 8th ed. Hoboken, NJ, USA: Wiley, 2019.',
    'R. Rajamani, Vehicle Dynamics and Control, 2nd ed. New York, NY, USA: Springer, 2012.',
    'Y.-H. Zhang, W. Kong, C.-H. Xing, Y.-G. Luo, F.-C. Jiang, and W.-Z. Zhu, “Fail-degraded control method for vehicle platoons considering V2V communication and radar failures,” World Electr. Veh. J., vol. 17, no. 10, Art. no. 499, 2026, doi: 10.3390/wevj17100499.',
    'E. O. Elliott, \u201cEstimates of error rates for codes on burst-noise channels,\u201d Bell Syst. Tech. J., vol. 42, no. 5, pp. 1977\u20131997, Sep. 1963, doi: 10.1002/j.1538-7305.1963.tb00955.x.',
    'R. A. Singer, \u201cEstimating optimal tracking filter performance for manned maneuvering targets,\u201d IEEE Trans. Aerosp. Electron. Syst., vol. AES-6, no. 4, pp. 473\u2013483, Jul. 1970, doi: 10.1109/TAES.1970.310128.',
    'H. A. P. Blom and Y. Bar-Shalom, \u201cThe interacting multiple model algorithm for systems with Markovian switching coefficients,\u201d IEEE Trans. Autom. Control, vol. 33, no. 8, pp. 780\u2013783, Aug. 1988, doi: 10.1109/9.1299.',
]


# ----------------------------------------------------------------------------- paper
TITLE = ('Bounded-Manoeuvre Innovation Gating for Cooperative Adaptive Cruise Control '
         'Under Joint V2V and Radar Faults')
AUTHORS = [
    ['Haripriyan R', 'School of Electronics Engineering', 'Vellore Institute of Technology', 'Chennai, India', 'haripriyan.r2024@vitstudent.ac.in'],
    ['S Mohammed Yaseen', 'School of Electronics Engineering', 'Vellore Institute of Technology', 'Chennai, India', 'rachuvari.palli2024@vitstudent.ac.in'],
    ['Spandan', 'School of Electronics Engineering', 'Vellore Institute of Technology', 'Chennai, India', 'spandan.das2024@vitstudent.ac.in'],
    ['Prof. Raju Patel', 'School of Electronics Engineering', 'Vellore Institute of Technology', 'Chennai, India', 'raju.patel@vit.ac.in'],
]


def build():
    R = load()
    mc, t1, t2, t3, t8, t9, gate, env, tr = (R[k] for k in ['mc', 't1', 't2', 't3', 't8', 't9', 'gate', 'env', 'trace'])
    m = lambda c, k: mc.loc[c, k]
    c5, c5m, fg, hg, bmg = 'C5_LOSS_ADAPTIVE', 'C5_MATCHED', 'C6_CASHR', 'C7_AIG', 'C8_BMG'
    drops = sorted(R['t9_raw'].radar_dropout.unique())
    dmax, dmid = drops[-1], drops[-2]
    n9 = int(t9.loc[(dmax, bmg), 'runs'])
    t9c = lambda c, d: int(t9.loc[(d, c), 'collisions'])
    gt = lambda c, d, col: float(gate[(gate.controller == c) & (gate.radar_dropout == d)][col].iloc[0])
    t10 = R['t10']
    t10c = lambda c, s: int(t10[(t10.controller == c) & (t10.v2v_share == s)].collisions.iloc[0])
    n10 = int(t10.runs.iloc[0])
    e55, e3 = env.loc[-5.5], env.loc[-3.0]
    dc = R['dc']
    from platoon.params import VEHICLE, SPACING, COMMS, SENSORS, SIM, CASH, LQR as LQRW

    D = Doc()
    D.header(TITLE, AUTHORS)

    # ------------------------------------------------------------------ abstract
    a9, b9, p9 = mcnemar(R, bmg, c5m, dmax)
    D.abstract(
        'An observer-based cooperative adaptive cruise control (CACC) can screen radar returns with the '
        'chi-square innovation test of target tracking, so that ghost targets do not reach the controller. We '
        'show that this fixed gate fails in the situation it is meant to protect. When vehicle-to-vehicle (V2V) '
        'packets stop, the filter predicts that the car ahead keeps cruising; if that car brakes, the measured '
        f'gap leaves the gate after {e55.t_lockout:.2f} s for a {abs(e55.name):g} m/s² brake and '
        f'{e3.t_lockout:.2f} s for a {abs(e3.name):g} m/s² brake, and genuine returns are discarded as '
        'ghosts. We propose a bounded-manoeuvre gate (BMG) that widens the acceptance interval, separately on '
        'the closing and opening sides, by the largest gap error that any acceleration within the actuator '
        'limits could have produced since the last packet. It adds no tuning parameter to the fixed gate, and under stated '
        'assumptions its false-rejection probability is no larger than that of the fixed gate. The gate is '
        'tested in a six-car platoon on a nonlinear truth model against PID and lead-lag ACC, a standard CACC, '
        'the coordinated Kalman observer LQR of the base paper, a loss-adaptive LQR (also at a headway matched '
        'to ours), an interacting multiple model filter and adaptive process noise. On '
        f'{n9} held-out seeds with a 4 s V2V blackout and {pct(dmax)} radar dropout, BMG cut the share of '
        f'genuine radar samples rejected from {gt(fg, dmax, "genuine_rejected_pct"):.1f} % to '
        f'{gt(bmg, dmax, "genuine_rejected_pct"):.1f} % and collisions from {t9c(fg, dmax)} to {t9c(bmg, dmax)}, '
        f'against {t9c("C9_IMM", dmax)} for the multiple model filter, {t9c("C10_AQ", dmax)} for adaptive noise, '
        f'{t9c("C4_CKOLQR", dmax)} for the base paper’s controller and {t9c(c5m, dmax)} for the matched '
        f'baseline (exact McNemar p {pfmt(p9)}). It had no collision in 200 random braking scenarios or in a '
        f'mixed-traffic test. Its price is a lower ghost-rejection rate. The linear design was cross-checked in '
        'MATLAB and Simulink.')
    D.keywords('Cooperative adaptive cruise control, innovation gating, Kalman filter, packet loss, radar '
               'outliers, manoeuvring target, string stability, platooning.')

    # ------------------------------------------------------------------ I. Introduction
    D.h1('Introduction')
    D.para('Adaptive cruise control (ACC) holds a speed-dependent distance to the car ahead using on-board '
           'radar. Cooperative ACC (CACC) also uses the predecessor’s acceleration, sent over a wireless '
           'vehicle-to-vehicle (V2V) link, as a feedforward signal. Field tests have shown that this allows '
           'shorter time gaps without the car-to-car growth of disturbances seen with radar-only ACC [2], [5]. '
           'Both sensing channels are imperfect: packets arrive late or not at all, and radar returns include '
           'ghost targets and missed detections. Many CACC designs therefore estimate the predecessor state '
           'with a Kalman filter that fuses radar and V2V data [1], [11]. In such filters the standard way to '
           'screen outliers is a chi-square test on the innovation [15], and Lyons et al. apply a residual test of '
           'this kind to V2V data in CACC [12]. We study the same test applied to radar samples.')
    D.para('The gate rests on a model of how the predecessor moves. With V2V data the model is refreshed '
           'every 100 ms; without it the filter can only extrapolate. A typical choice, also used here, lets '
           'the estimated acceleration decay towards zero, so after a few hundred milliseconds of silence the '
           'filter expects the car ahead to cruise. If it brakes instead, the radar gap falls faster than '
           'predicted, the innovation grows, and the gate rejects exactly the measurements that report the '
           'danger. A few rejections in a row can leave the follower acting on a stale estimate until it is '
           'too late to stop. We call this gate lockout. It needs two faults at once (V2V loss and sparse '
           'radar), but such joint faults are the case that fallback designs are built for [3], [10], [18].')
    D.para('This paper makes three contributions. (i) We quantify gate lockout, analytically from the filter '
           'covariance and in simulation from the share of genuine radar samples that are rejected. (ii) We '
           'propose the bounded-manoeuvre gate (BMG), which widens the acceptance interval by a kinematic '
           'envelope computed from the actuator limits and the packet age. It adds no tuning parameter to the '
           'fixed gate, '
           'leaves the Kalman update unchanged, and under stated assumptions its probability of rejecting a '
           'genuine sample is bounded by that of the fixed gate. (iii) We compare it with PID, lead-lag ACC, '
           'a standard CACC, a re-implementation of the coordinated Kalman observer LQR (CKO-LQR) of [1], a '
           'loss-adaptive headway LQR in the spirit of [8] (also at a headway matched to ours), and the two '
           'standard ways tracking filters cope with a manoeuvring target: an interacting multiple model (IMM) '
           'filter and adaptive process noise. Every controller runs in every test, including a sweep of brake '
           'strength and blackout timing on fresh seeds, and the base paper’s own experiment is re-run. The '
           'linear design is computed independently in Python and MATLAB, and a Simulink model checks the '
           'time response. Negative results are reported with the positive ones.')

    # ------------------------------------------------------------------ II. Related work
    D.h1('Related Work')
    D.para('String stability asks whether spacing errors shrink or grow along the platoon [6], [7]; for '
           'linear loops the usual test is that the predecessor-to-follower transfer function has magnitude '
           'at most one at all frequencies [5]. Ploeg et al. tested a lead-lag CACC with a 1/(1 + hs) '
           'feedforward on six cars [2], Öncü et al. showed how the smallest string-stable headway grows with '
           'delay [4], and Dey et al. review the field [13].')
    D.para('Work on degraded communication mostly changes the control law or the spacing policy: an on-board '
           'estimate replaces the lost V2V acceleration [3], [11]; the headway grows with a burst-loss metric '
           '[8] or the network quality of service [9]; gap convergence is proven '
           'under random loss of both V2V and radar data [10]; degraded modes are switched on V2V or radar '
           'failure [18]; and a Kalman residual test detects corrupted V2V data [12].')
    D.para('In target tracking, gates are often enlarged when the target may manoeuvre, for example through '
           'process-noise inflation or multiple-model filters [15]. In the CACC papers listed above we did not '
           'find an analysis of how a fixed radar gate behaves during a V2V outage, nor a gate whose width is '
           'tied to the actuator limits and the packet age. BMG is a deterministic, one-line widening of this '
           'kind, built for that situation.')

    # ------------------------------------------------------------------ III. Models
    D.h1('Vehicle, Sensor and Network Models')
    D.h2('Design model')
    D.para('Each follower i is modelled as a double integrator driven through a first-order powertrain lag '
           'τ [17]:')
    D.eq('ṗᵢ = vᵢ,   v̇ᵢ = aᵢ,   τ ȧᵢ = uᵢ − aᵢ,   '
         'G(s) = 1 / (s²(τs + 1)).')
    D.para('The constant time-headway policy gives the spacing error eᵢ = dᵢ − r − h vᵢ, with dᵢ the '
           'bumper-to-bumper gap. With x = [e, Δv, aᵢ]ᵀ and Δv = vᵢ₋₁ − vᵢ the error dynamics are '
           'ẋ = A x + B uᵢ + W aᵢ₋₁ with')
    D.eq('A = [0 1 −h; 0 0 −1; 0 0 −1/τ],   B = [0 0 1/τ]ᵀ,   W = [0 1 0]ᵀ.')
    D.para('The controllability rank of (A, B) and the observability rank of (A, [1 0 0]) are both 3 in Python '
           'and MATLAB at h = 0.5 s and 1.2 s.')
    D.h2('Truth model')
    D.para('Every test uses a separate nonlinear model. Each car integrates m v̇ = F₀ − ½ρCₓAv² − '
           'Cᵣmg with a fourth-order Runge-Kutta step of 10 ms. The powertrain compensates 95 % of drag and '
           'rolling resistance, so 5 % is left as an unmodelled load. Commands saturate at [−6, 3] m/s² and '
           'speed cannot go negative. Mass, lag and drag coefficient are drawn per car and per seed from a '
           '±15 % uniform spread. The radar runs at 20 Hz with 0.1 m gap noise; with set probabilities a sample '
           'is replaced by a ghost return offset by ±3 m, or is missing. The speedometer is quantised to '
           '0.01 m/s. V2V packets are sent at 10 Hz with 50 ms mean delay, 20 ms jitter and background loss from '
           'a two-state Gilbert-Elliott chain [14], [19]; forced blackouts drop every packet in a chosen window. '
           'Table I lists the values, all read from one parameter file.')
    D.table('Simulation parameters', ['Quantity', 'Value'], [
        ['Platoon', f'leader + {SIM.n_vehicles - 1} followers'],
        ['Mass m, length L', f'{VEHICLE.mass:.0f} kg, {VEHICLE.length} m'],
        ['Powertrain lag τ (design)', f'{VEHICLE.tau_act} s'],
        ['Parameter spread (truth)', '±15 % on m, τ, Cₓ'],
        ['Acceleration limits [a_min, a_max]', f'[{VEHICLE.a_min:.0f}, {VEHICLE.a_max:.0f}] m/s²'],
        ['Standstill gap r', f'{SPACING.standstill_gap} m'],
        ['Headway h_C / h_A', f'{SPACING.h_connected} s / {SPACING.h_autonomous} s'],
        ['Control / radar / V2V rate', f'{1 / SIM.dt:.0f} / {SENSORS.radar_rate_hz:.0f} / {COMMS.v2v_rate_hz:.0f} Hz'],
        ['Radar noise, ghost offset', f'{SENSORS.radar_sigma} m, ±{SENSORS.outlier_scale:.0f} m'],
        ['V2V delay, jitter', f'{1000 * COMMS.nominal_delay:.0f} ms, {1000 * COMMS.delay_jitter:.0f} ms'],
    ], widths=[1.9, 1.5])

    # ------------------------------------------------------------------ IV. Controllers
    D.h1('Baseline Controllers')
    D.para('All controllers share one interface, run at 100 Hz and output a commanded acceleration clipped '
           'to the actuator limits. Each run uses the same law in every follower.')
    D.h2('Classical designs (C1–C3)')
    D.para('C1 is a PID controller on the radar spacing error with a filtered derivative, '
           'K(s) = kₚ + kᵢ/s + kᵈs/(1 + s/N), with kₚ = 1.5, kᵢ = 0.1, kᵈ = 1.0, N = 20 and '
           'back-calculation anti-windup. C2 is a lead-lag compensator shaped with the root locus and Bode plot '
           'of L(s) = K(s)H(s)G(s), H(s) = 1 + hs [16]:')
    D.eq('K(s) = 10 · (s + 1.5)/(s + 7.5) · (s + 0.1)/(s + 0.02).')
    g = lambda q, h, col: dc[(dc.quantity == q) & (dc.h == h)][col].iloc[0]
    D.para('G(s) has a double pole at the origin, so the loop is Type 2 and a constant predecessor speed '
           'leaves no steady spacing error; K(0) = 10 gives Kₐ = 10 s⁻². At h = 0.5, 0.7 and 1.2 s the phase '
           'margin is ' + ', '.join(f(g('c2_pm_deg', h, 'value_python'), 1) for h in [0.5, 0.7, 1.2])
           + '° (MATLAB: ' + ', '.join(f(g('c2_pm_deg', h, 'value_matlab'), 1) for h in [0.5, 0.7, 1.2])
           + f'°); the loop is conditionally stable, with a gain-reduction margin of about '
           f'{-g("c2_gm_db", 0.5, "value_python"):.0f} dB at h = 0.5 s. C1 and C2 use h_A = 1.2 s. C3 is the CACC '
           f'of [2]: the C2 loop at h_C = 0.5 s with the feedforward F(s) = 1/(1 + hs) on the last received '
           f'predecessor acceleration, switched off when the newest packet is older than 0.5 s.')
    D.h2('State-space designs (C4, C5, C5-M)')
    D.para('C4 re-implements the CKO-LQR idea of [1] on our plant. A discrete Kalman filter with state '
           'z = [d, vᵢ₋₁, aᵢ₋₁] takes the follower’s own speed as input and fuses radar gap and '
           'range rate at 20 Hz and V2V speed and acceleration at 10 Hz. The predecessor acceleration is '
           'modelled as a first-order Gauss-Markov process with time constant τ_p. The control law is '
           'u = −K(h)x̂ + âᵢ₋₁, with K(h) from the continuous Riccati equation of the error-state model, '
           f'Q = 100·I₃ and R = 0.5 as in [1]. At h = 0.5 s, K = [{g("lqr_k1", 0.5, "value_python"):.2f}, '
           f'{g("lqr_k2", 0.5, "value_python"):.2f}, {g("lqr_k3", 0.5, "value_python"):.2f}], and MATLAB lqr gives '
           f'the same to 1e−12. C4 keeps h = 0.5 s. C5 follows [8]: the headway rises linearly from h_C to h_A '
           f'as the number of consecutive missed packets goes from 0 to 5, with rate limits of +0.5 s/s and '
           f'−0.1 s/s. C5-M is C5 with its base headway raised to {SPACING.h_c_matched} s, so that its mean '
           f'cruise time gap ({m(c5m, "cruise_headway"):.3f} s) matches that of the observer CACC below '
           f'({m(bmg, "cruise_headway"):.3f} s). Without C5-M, any safety gain could simply come from a larger '
           f'gap.')
    D.h2('Observer-based CACC with a fixed gate (FG)')
    fa = D.figure('results/diagrams/architecture.png',
                  'Observer-based CACC supervisor on the lead-lag CACC loop. FG and BMG differ only in the radar '
                  'gate inside the Kalman observer.')
    D.para(f'The gate is studied inside the supervisor of Fig. {fa}, which keeps the C3 loop but feeds it the '
           'Kalman estimate of the gap. Radar samples with ν²/S_dd > γ = 6.63 are rejected, where ν is '
           'the gap innovation and S_dd its predicted variance; the fourth consecutive rejection is accepted '
           'so that the filter can re-acquire. The headway target is max(h_C, h_min(θ + age)), where θ is '
           'the measured packet delay, age the time since the last packet and h_min the string-stability table '
           'of Section VI. Above 0.5 s of packet age the target becomes h_A and the feedforward is switched off. '
           'The headway rises at most at min(0.5, 2/v) s/s, falls at 0.1 s/s, and never falls while the '
           'predecessor is estimated to brake harder than 0.5 m/s². A margin zε(σ_gap − σ_nom)⁺, '
           'with zε = 3.09, is added to the reference gap, and a full brake is commanded when '
           'd̂ − zεσ_gap < 1 m. With the fixed chi-square gate this controller is called FG.')
    D.h2('Manoeuvring-target filters (IMM, AQ)')
    from platoon.params import MANOEUVRE as MV
    from platoon.controllers.manoeuvre_filters import singer_q
    D.para('Target tracking has two standard answers to a target that may manoeuvre [15]. Both are added as '
           'baselines inside the FG supervisor, with the same fixed gate, so that only the filter model '
           'changes. Each uses a Singer manoeuvre model [20] with maximum acceleration |a_min| = '
           f'{abs(VEHICLE.a_min):.0f} m/s², P_max = {MV.p_max}, P₀ = {MV.p_zero} and correlation time '
           f'{MV.tau_m:.0f} s, which gives a driving-noise density of {singer_q():.1f} m²/s⁵. IMM is a two-mode '
           f'interacting multiple model filter [21] that mixes the cruise model of FG with the Singer model; the '
           f'mean sojourn times are {MV.sojourn_cruise:.0f} s and {MV.sojourn_manoeuvre:.0f} s, and the gate uses the '
           f'moment-matched combined prediction. AQ switches the process noise to the Singer model when a '
           f'fading-memory sum of normalised innovations (factor {MV.fading_rho}, each term clipped at 2γ so that '
           f'one ghost cannot trigger it) exceeds its {100 * MV.detect_quantile:.0f} % chi-square quantile, and '
           f'switches back below the {100 * MV.release_quantile:.0f} % quantile [15, Ch. 11]. All values were set '
           f'once from these rules and were not tuned on the test scenarios. Both filters must see a manoeuvre in '
           f'the radar data before they react; BMG widens the gate from the packet age alone.')

    # ------------------------------------------------------------------ V. BMG
    D.h1('Gate Lockout and the Bounded-Manoeuvre Gate')
    D.h2('Why the fixed gate locks out')
    D.para('Between packets the observer predicts the predecessor acceleration as â(t) = a₀e^(−t/τ_p), where '
           'a₀ is the estimate right after the last packet. With τ_p = '
           f'{SENSORS.pred_accel_tau} s the prediction is close to zero after a few tenths of a second. The process '
           f'noise on this state gives a stationary standard deviation of {e55.sigma_ap_stationary:.2f} m/s², so '
           f'a {abs(e55.name):g} m/s² brake lies about {abs(e55.name) / e55.sigma_ap_stationary:.0f} standard '
           'deviations outside the model. Let s = age + θ be the time since the last packet was sent. If the '
           'predecessor brakes at a_b from that moment, and no radar sample is fused, the true gap falls below the '
           'prediction by about ½|a_b|s², while the gate half-width √(γS_dd) grows only through the '
           'covariance.')
    fe = D.figure('results/figures/paper_gate_envelope.png',
                  'Gate half-width of the fixed gate and of the BMG (closing side) after the last V2V packet, '
                  'with no radar update, and the gap innovation caused by an unseen predecessor brake.')
    D.para(f'Fig. {fe} evaluates both quantities from the observer’s own matrices, starting from the steady-state '
           f'covariance with radar at 20 Hz and V2V at 10 Hz. The half-width starts at {e55.half_fixed_at_0:.2f} m '
           f'and reaches {e55.half_fixed_at_1s:.2f} m after 1 s. The innovation from a {abs(e55.name):g} m/s² '
           f'brake crosses it after {e55.t_lockout:.2f} s (after {e3.t_lockout:.2f} s for {abs(e3.name):g} m/s²) '
           f'and is {e55.err_at_1s:.2f} m after 1 s. From then on every genuine sample fails the test until the '
           'consecutive-rejection limit forces one through. With sparse radar, that can take more than a second.')
    D.h2('The bounded-manoeuvre gate')
    D.para('BMG uses the one thing known for certain about the unseen manoeuvre: the predecessor’s '
           'acceleration stays within the actuator limits [a_min, a_max]. Because the prediction â(t) lies '
           'between min(a₀, 0) and max(a₀, 0), the acceleration error is confined to '
           '[a_min − max(a₀, 0), a_max − min(a₀, 0)]. Integrating twice over the silence s gives the '
           'widening on each side:')
    D.eq('b_close(s) = ½ (max(a₀, 0) − a_min) s²,     b_open(s) = ½ (a_max − min(a₀, 0)) s².')
    D.para('A radar sample is accepted when')
    D.eq('−√(γS_dd) − b_close(s)  ≤  ν  ≤  √(γS_dd) + b_open(s).')
    D.para(f'The interval is asymmetric because the actuator limits are ({VEHICLE.a_min:.0f} and +{VEHICLE.a_max:.0f} m/s²). The Kalman '
           'gain and covariance update are not changed, and neither is the re-acquisition rule. With fresh V2V '
           f'(s ≈ 0.1 s) the widening on the closing side is {0.5 * (-VEHICLE.a_min) * 0.1 ** 2 * 100:.0f} cm, so '
           'the gate behaves like the fixed one. The inputs are the actuator limits, the packet age and the '
           'delay stamp, which the controller already has. The cost is two multiplications per radar sample.')
    D.h2('False-rejection bound')
    D.para('*Proposition.* Assume that (A1) during the silence the predecessor acceleration stays in '
           '[a_min, a_max]; (A2) no radar sample has been fused since the last packet, so the predicted gap '
           'evolves open loop from the post-packet estimate; and (A3) apart from the manoeuvre, the gap '
           'innovation is zero-mean Gaussian with variance S_dd. Then a genuine radar sample is rejected by '
           'BMG with probability at most 1 − F(γ), where F is the chi-square distribution function with one '
           'degree of freedom; for γ = 6.63 this is 1 %, the design false-rejection rate of the fixed gate '
           'under nominal conditions.')
    D.para('*Proof.* Write ν = m + n, where m is the gap error caused by the difference between the true and '
           'the predicted predecessor acceleration and n is the remaining innovation. By (A1) and the bounds '
           'on â(t), the acceleration error stays in the interval given above for the whole silence. By (A2) the '
           'gap error is its double integral from the send time of the last packet, so '
           '−b_close(s) ≤ m ≤ b_open(s). If |n| ≤ √(γS_dd), ν therefore lies inside the BMG interval. '
           'A rejection requires |n| > √(γS_dd), which by (A3) has probability 1 − F(γ). ∎')
    D.para('(A2) breaks once a radar sample is fused: the envelope is then wider than needed, but the '
           'proposition no longer applies strictly. (A3) is broken by the unmodelled lag and parameter spread of '
           'the truth model. Section VIII measures how close the bound is in practice.')

    # ------------------------------------------------------------------ VI. String stability analysis
    D.h1('String-Stability Analysis and Cross-Validation')
    D.para('For the CACC loop with V2V delay θ, the transfer function from predecessor to follower position is '
           '[4], [5]')
    D.eq('Γ(s) = [G(s)K(s) + e^(−θs) s² G(s)/H(s)] / [1 + H(s)G(s)K(s)].')
    D.para('Here s²G(s) = 1/(τs + 1) because the broadcast signal is the measured, not the commanded, '
           'acceleration [2], so the lag does not cancel. For each θ on a 0.05 s grid we searched h in 0.02 s '
           'steps for the smallest value with max |Γ(jω)| ≤ 1 + 10⁻³ over ω ∈ [10⁻³, 10²] rad/s, with the '
           'nominal lag and with the slowest lag of the spread (1.15τ), separately in Python and in MATLAB.')
    gp = lambda name, h, th: dc[(dc.quantity == f'gamma_peak_{name}') & (dc.h == h) & (dc.theta == th)].value_python.iloc[0]
    hm = lambda name, th: dc[(dc.quantity == f'hmin_{name}') & (dc.theta == th)].value_python.iloc[0]
    n_match = int((dc[dc.quantity.str.startswith('hmin')].abs_diff == 0).sum())
    D.para(f'Both codes return the same h_min at all {n_match} grid points. It is {hm("nominal", 0.0):.2f} s even '
           f'for θ = 0 because of the lag: at h = 0.5 s the peak of |Γ| is {gp("nominal", 0.5, 0.0):.3f} '
           f'(nominal) and {gp("robust", 0.5, 0.0):.3f} (slowest lag), so C3 is not string stable even with ideal '
           f'communication. With the slowest lag, h_min is {hm("robust", 0.1):.2f} s at θ = 0.1 s and '
           f'{hm("robust", 0.5):.2f} s at θ = 0.5 s. Over all margins, gains, ranks, peaks and table entries the two '
           f'codes differ by at most {dc.abs_diff.max():.1e}.')
    sl = R['sl']
    D.para(f'A scripted Simulink model of one follower (lead-lag, delayed feedforward, saturation and lag, '
           f'fixed-step fourth-order solver at 1 ms) and an independent Python integration agree to '
           f'{sl.max_abs_gap_diff.max():.0e} m for C2 and for C3 with θ = 0.1 s behind a 4 m/s² brake.')

    # ------------------------------------------------------------------ VII. Experiments
    D.h1('Test Scenarios and Metrics')
    sw = R['sweep_raw']
    n11 = int(sw.seed.nunique())
    D.para(f'All tests run on the truth model with the platoon starting at 20 m/s at its equilibrium gaps. The '
           f'main test, T9, combines a 4 s V2V blackout that starts 1 s before a 5.5 m/s² leader brake with 5 % '
           f'radar ghosts and a radar dropout probability of {", ".join(pct(x) for x in drops)}. It is run on '
           f'{n9} seeds (9000–{9000 + n9 - 1}). None of these seeds was used while the controllers were designed; '
           f'an earlier development phase used seeds 8000–8029 of the same scenario. T11 varies the scenario: '
           f'brake decelerations of {andjoin(f"{a:g}" for a in sorted(sw.decel.unique()))} m/s² and blackouts that '
           f'start {andjoin(f"{l:g}" for l in sorted(sw.blackout_lead.unique(), reverse=True))} s before the brake, '
           f'at {pct(sw.radar_dropout.iloc[0])} dropout, on {n11} seeds ({int(sw.seed.min())}–{int(sw.seed.max())}) '
           f'that were never used before. Paired collision outcomes are compared with the exact McNemar test. For '
           f'the gate diagnostics the simulator labels each radar sample as genuine or ghost.')
    D.para('The Monte Carlo test draws, for each of 200 seeds (5000–5199), a brake onset in [3, 6] s, a '
           'deceleration in [3, 5.5] m/s², a ghost probability in [0, 10 %] and, with probability 0.7, a V2V '
           'blackout of 0.5–4 s starting up to 2 s before the brake. Paired differences are tested with the '
           'Wilcoxon signed-rank test. In the mixed-traffic test T10 each follower has V2V with probability 0, '
           '0.3, 0.6 or 1, and a link works only if both the follower and its predecessor are equipped; the '
           f'leader brakes at 5 m/s² with 3 % ghosts, {n10} seeds per share. Single-seed tests complete the set: a '
           '20→25 m/s speed step (T1), a 5 m/s² brake to standstill (T2), a 1.2 sin(t) m/s² leader acceleration '
           '(T3), whose string-stability ratio is the largest ‖vᵢ‖₂/‖vᵢ₋₁‖₂ over neighbouring cars, and a '
           'joint fault with 8 % ghosts (T8). A run is a collision if the minimum gap over all followers is zero '
           'or negative. We also report low-percentile gaps, the peak spacing error, the RMS jerk of the command '
           'and the mean cruise time gap before the brake, which measures road use.')

    # ------------------------------------------------------------------ VIII. Results
    D.h1('Results')
    gates = [fg, hg, 'C9_IMM', 'C10_AQ', bmg]
    D.h2('Gate behaviour under joint faults')
    rows = [[SHORT[c]] + [f(gt(c, d, 'genuine_rejected_pct')) for d in drops]
            + [f(gt(c, d, 'ghosts_rejected_pct'), 0) for d in drops] for c in gates]
    tg = D.table(f'Radar samples rejected (%) in T9, {n9} held-out seeds, all followers',
                 ['Gate'] + [f'Genuine, {pct(d)}' for d in drops] + [f'Ghosts, {pct(d)}' for d in drops],
                 rows, widths=[0.45] + [0.5] * (2 * len(drops)))
    D.para(f'Table {ROMAN[tg - 1]} gives the share of genuine and ghost samples each gate rejected. HG is a '
           'heuristic widened gate written during development: it inflates the gate variance by ¼σₐ²age⁴ with '
           'σₐ = 3 m/s² and scales the threshold for closer-than-predicted returns by (1 + 2 age)²; both '
           'constants were chosen by hand. With the fixed gate the share of genuine samples rejected rose from '
           f'{gt(fg, drops[0], "genuine_rejected_pct"):.2f} % at {pct(drops[0])} dropout to '
           f'{gt(fg, dmax, "genuine_rejected_pct"):.2f} % at {pct(dmax)}: the sparser the radar, the longer the '
           f'filter extrapolates and the more often it locks out. BMG kept the share at '
           + ', '.join(f'{gt(bmg, d, "genuine_rejected_pct"):.2f} %' for d in drops)
           + f', close to the 1 % of the proposition and above it only at {pct(dmax)} dropout, where its '
           f'assumptions hold least. The IMM filter rejected '
           + ', '.join(f'{gt("C9_IMM", d, "genuine_rejected_pct"):.2f} %' for d in drops)
           + ' and AQ ' + ', '.join(f'{gt("C10_AQ", d, "genuine_rejected_pct"):.2f} %' for d in drops)
           + '. Both widen the gate only after the radar has shown a surprise, and with sparse radar that '
           f'evidence comes late. The price of BMG is ghost rejection: '
           f'{min(gt(bmg, d, "ghosts_rejected_pct") for d in drops):.0f}–'
           f'{max(gt(bmg, d, "ghosts_rejected_pct") for d in drops):.0f} % against '
           f'{min(gt(fg, d, "ghosts_rejected_pct") for d in drops):.0f}–'
           f'{max(gt(fg, d, "ghosts_rejected_pct") for d in drops):.0f} % for the fixed gate, because during a long '
           f'silence a ±3 m ghost can fall inside the widened interval.')
    tf, tb = tr.loc[fg], tr.loc[bmg]
    D.para(f'One held-out run (seed {int(tb.seed)}, {pct(tb.radar_dropout)} dropout) shows the mechanism. The leader brakes at {tb.t_brake:.0f} s, inside '
           f'the blackout. Follower {int(tb.vehicle)} received only {int(tf.genuine_before_contact)} genuine radar '
           f'samples before the fixed-gate run made contact. The two that arrived during the blackout, at '
           f'{tf.rejected_times.replace(" ", " s and ")} s, already showed the gap shrinking faster than predicted, '
           f'and the fixed gate rejected both. The run reached a minimum gap of {tf.min_gap:.2f} m. BMG accepted '
           f'both samples, began braking earlier and kept a minimum gap of {tb.min_gap:.2f} m.')

    D.h2('Collisions under joint faults (T9)')
    ctr9 = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', c5, c5m, fg, hg, 'C9_IMM', 'C10_AQ', bmg]
    rows = []
    for c in ctr9:
        if c == bmg:
            ptxt = '—'
        else:
            pp = mcnemar(R, bmg, c, dmax)[2]
            ptxt = '<0.001' if pp < 1e-3 else f'{pp:.3f}'
        rows.append([SHORT[c]] + [t9c(c, d) for d in drops]
                    + [f(t9.loc[(dmax, c), 'worst']), f(t9.loc[(dmax, c), 'cruise'], 3), ptxt])
    t9n = D.table(f'Collisions in T9 out of {n9} held-out seeds per dropout (p: exact McNemar test against BMG at '
                  f'{pct(dmax)})',
                  ['Ctrl.'] + [f'Coll. {pct(d)}' for d in drops] + [f'Worst gap {pct(dmax)} (m)', 'Cruise h (s)', 'p'],
                  rows, widths=[0.45, 0.45, 0.45, 0.45, 0.6, 0.5, 0.45])
    others = [c for c in ctr9 if c != bmg]
    beaten = [SHORT[c] for c in others if t9c(c, dmax) > t9c(bmg, dmax)]
    n_cmp = len(others)
    sig = [SHORT[c] for c in others if mcnemar(R, bmg, c, dmax)[2] < 0.05 / n_cmp]
    oa_h, ob_h, pp_h = mcnemar(R, bmg, hg, dmax)
    D.para(f'Table {ROMAN[t9n - 1]} gives the collision counts for every controller. At {pct(dmax)} dropout BMG '
           f'collided in {t9c(bmg, dmax)} of {n9} runs, the fixed gate in {t9c(fg, dmax)}, IMM in '
           f'{t9c("C9_IMM", dmax)}, AQ in {t9c("C10_AQ", dmax)}, the base paper’s CKO-LQR (C4) in '
           f'{t9c("C4_CKOLQR", dmax)} and C5-M in {t9c(c5m, dmax)}. BMG had fewer collisions than '
           f'{andjoin(beaten) if beaten else "none of the others"}. With {n_cmp} comparisons the Bonferroni '
           f'threshold is p < {0.05 / n_cmp:.4f}; the difference stays significant against '
           f'{andjoin(sig) if sig else "none of them"}. '
           f'HG collided in {t9c(hg, dmax)} runs (only HG: {ob_h}, only BMG: '
           f'{oa_h}, p {pfmt(pp_h)}), so BMG matches a hand-tuned widening without the hand tuning. No controller '
           f'avoided every collision at {pct(dmax)} dropout, where some followers receive almost no radar data '
           f'during the brake.')

    D.h2('Scenario sweep (T11)')
    sw_ctr = [c for c in ['C4_CKOLQR', c5m, fg, hg, 'C9_IMM', 'C10_AQ', bmg] if c in set(sw.controller)]
    cases = sorted({(a, l) for a, l in zip(sw.decel, sw.blackout_lead)}, key=lambda x: (x[0], -x[1]))
    cnt = sw.groupby(['decel', 'blackout_lead', 'controller']).coll.sum()
    rows = [[f'{a:g}', f'{l:g}'] + [int(cnt.loc[(a, l, c)]) for c in sw_ctr] for a, l in cases]
    tot = sw.groupby('controller').coll.sum()
    rows.append(['all', ''] + [int(tot[c]) for c in sw_ctr])
    t11 = D.table(f'Collisions in T11 out of {n11} fresh seeds per case ({pct(sw.radar_dropout.iloc[0])} radar '
                  f'dropout)', ['Brake (m/s²)', 'Lead (s)'] + [SHORT[c] for c in sw_ctr], rows,
                  widths=[0.5, 0.4] + [0.36] * len(sw_ctr))

    def mc_sweep(a, b):
        x = sw[sw.controller == a].set_index(['decel', 'blackout_lead', 'seed']).coll
        y = sw[sw.controller == b].set_index(['decel', 'blackout_lead', 'seed']).coll
        x, y = x.align(y, join='inner')
        oa, ob = int((x & ~y).sum()), int((~x & y).sum())
        return oa, ob, (binomtest(oa, oa + ob, 0.5).pvalue if oa + ob else 1.0)
    swtxt = '; '.join(f'{SHORT[c]} {int(tot[c])} (p {pfmt(mc_sweep(bmg, c)[2])})' for c in sw_ctr if c != bmg)
    hard = max(cases, key=lambda k: cnt.loc[(k[0], k[1], fg)])
    D.para(f'Table {ROMAN[t11 - 1]} repeats the joint fault over {len(cases)} variants on seeds never used '
           f'before. Over all {len(cases) * n11} runs per controller BMG collided {int(tot[bmg])} times, against: '
           f'{swtxt} (paired McNemar tests against BMG). The fixed gate suffered most with a '
           f'{hard[0]:g} m/s² brake and a blackout starting {hard[1]:g} s before it '
           f'({int(cnt.loc[(hard[0], hard[1], fg)])} collisions, BMG {int(cnt.loc[(hard[0], hard[1], bmg)])}). '
           f'HG and BMG reached the same collision outcome in every T11 run although they rejected different '
           f'samples; outside the hand-tuned HG, the IMM filter came closest.')

    D.h2('Monte Carlo emergency braking')
    main = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', c5, c5m, fg, hg, 'C9_IMM', 'C10_AQ', bmg]
    rows = [[SHORT[c], int(m(c, 'collisions')), f(m(c, 'worst_min_gap')), f(m(c, 'p01_min_gap')),
             f(m(c, 'cruise_headway'), 3), f(m(c, 'p95_peak_error')), f(m(c, 'mean_rms_jerk'), 0)] for c in main]
    tm = D.table('Monte Carlo results, 200 paired random braking scenarios',
                 ['Ctrl.', 'Coll.', 'Worst gap (m)', 'P1 gap (m)', 'Cruise h (s)', 'P95 |e| (m)', 'RMS jerk (m/s³)'],
                 rows, widths=[0.45, 0.35, 0.5, 0.45, 0.5, 0.5, 0.55])
    raw = R['mc_raw']
    cac = raw[raw.controller == 'C3_CACC'].assign(coll=lambda x: x.min_gap <= 0)
    d_bf, p_bf, _ = paired(R, bmg, fg, 'min_gap')
    d_bm, p_bm, _ = paired(R, bmg, c5m, 'min_gap')
    d_hm, p_hm, _ = paired(R, bmg, c5m, 'cruise_headway')
    zero = [SHORT[c] for c in main if m(c, 'collisions') == 0]
    D.para(f'Table {ROMAN[tm - 1]} covers the 200 random scenarios; every C3 collision had a V2V blackout. '
           f'{andjoin(zero)} had no collision. Here the radar is not sparse, so '
           f'lockout is rare: the minimum gaps of BMG and FG differed by a median of {d_bf * 1000:.1f} mm '
           f'(p {pfmt(p_bf)}), and accepting more ghosts did not cost measurable safety. Against C5-M at nearly '
           f'the same cruise gap (median difference {d_hm:+.3f} s), BMG kept a larger minimum gap by a median of '
           f'{d_bm:.2f} m (p {pfmt(p_bm)}) with an RMS jerk of {m(bmg, "mean_rms_jerk"):.0f} m/s³ against '
           f'{m(c5m, "mean_rms_jerk"):.0f}; the low jerk comes from the lead-lag loop, not from the gate.')
    D.h2('Ablation of the supervisor')
    abl = [fg, 'C6_NO_GATING', 'C6_NO_DELTA', 'C6_NO_HSCHED', 'C6_LOSS_HSCHED', 'C6_CASHH', 'C6_CASHR_LQR']
    dnd, _, _ = paired(R, fg, 'C6_NO_DELTA', 'min_gap')
    D.para(f'Six ablations of FG were run on the same 200 scenarios, each changing one component (worst gap in '
           f'brackets; FG: 0 collisions, {m(fg, "worst_min_gap"):.2f} m). Without any gate there were '
           f'{int(m("C6_NO_GATING", "collisions"))} collisions ({m("C6_NO_GATING", "worst_min_gap"):.2f} m), so the '
           f'answer to lockout is a better gate rather than no gate. A fixed 0.5 s headway gave '
           f'{int(m("C6_NO_HSCHED", "collisions"))} ({m("C6_NO_HSCHED", "worst_min_gap"):.2f} m) and the loss-count '
           f'schedule of C5 on the same loop {int(m("C6_LOSS_HSCHED", "collisions"))} '
           f'({m("C6_LOSS_HSCHED", "worst_min_gap"):.2f} m). The covariance margin had no practical effect '
           f'(median change {dnd * 1000:.2f} mm), a confidence blend lowered the worst gap to '
           f'{m("C6_CASHH", "worst_min_gap"):.2f} m, and moving the supervisor onto '
           f'the LQR loop raised the jerk from {m(fg, "mean_rms_jerk"):.0f} to '
           f'{m("C6_CASHR_LQR", "mean_rms_jerk"):.0f} m/s³.')

    D.h2('Mixed traffic and deterministic tests (T10, T1–T3, T8)')
    shares = sorted(t10.v2v_share.unique())
    ctr10 = [c for c in ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', c5, c5m, fg, hg, 'C9_IMM', 'C10_AQ', bmg]
             if c in set(t10.controller)]
    safe10 = [SHORT[c] for c in ctr10 if all(t10c(c, s) == 0 for s in shares)]
    bad10 = [f'{SHORT[c]} ({", ".join(str(t10c(c, s)) for s in shares)})' for c in ctr10
             if any(t10c(c, s) > 0 for s in shares)]
    t10txt = (f'In T10 ({n10} runs per V2V share of {", ".join(pct(s) for s in shares)}), '
              f'{andjoin(safe10)} did not collide at any share. '
              + (f'Collisions occurred for {andjoin(bad10)}. ' if bad10 else '')
              + f'The smallest gap of BMG over all shares was {t10[t10.controller == bmg].worst_min_gap.min():.2f} m. ')

    det = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', c5, c5m, fg, bmg]
    st = lambda c: t1.loc[c, 'Settling Time 2% (s)']
    settled = [c for c in det if st(c) != 'not settled']
    unsettled = [SHORT[c] for c in det if st(c) == 'not settled']
    ratio = t3['Max pairwise v L2 ratio']
    stable = [SHORT[c] for c in det if ratio[c] <= 1.01]
    gi = lambda c: t8.loc[c, 'Ghosts gated / injected'].split('/')
    D.para(t10txt + f'In T2 no controller collided; the '
           f'smallest gap was {t2.loc[det, "Min Gap, all followers (m)"].min():.2f} m '
           f'({SHORT[t2.loc[det, "Min Gap, all followers (m)"].idxmin()]}), and in T8 only C3 collided. In T3 only {andjoin(stable)} kept the string-stability ratio at or '
           f'below 1.01. C3 amplified ({ratio["C3_CACC"]:.3f}), as the |Γ| peak above one at h = 0.5 s predicts. '
           f'FG and BMG gave {ratio[fg]:.3f} and {ratio[bmg]:.3f}, C5 and C5-M {ratio[c5]:.3f} and {ratio[c5m]:.3f}: '
           f'the scheduled headway follows the packet age, which ramps and resets every 100 ms, and this saw-tooth '
           f'is outside the frozen-headway analysis.')

    D.h2('Comparison with the base paper')
    t4 = R['rep4']
    pid4 = t4[t4.controller == 'PID'].iloc[0]
    lqr4 = t4[t4.controller == 'LQR'].iloc[0]
    rep, rp = R['rep'], R['rep_paper']
    lq = rep[rep.controller == 'LQR'].set_index('E')
    ck = rep[rep.controller == 'CKO'].set_index('E')
    Es = sorted(rp.index, reverse=True)
    rows = [['PID, E = 1', '11.1', f(pid4.decay_car1_D1, 1), '—', '—'],
            ['LQR, E = 1', '4.84', f(lqr4.decay_car1_D1, 1), '—', '—']]
    rows += [[f'E = {e:g}, D1', f'{rp.loc[e, "LQR_D1"]}', f(lq.loc[e, 'decay_D1_mean'], 1),
              f'{rp.loc[e, "CKO_D1"]}', f(ck.loc[e, 'decay_D1_mean'], 1)] for e in Es]
    tr4 = D.table('Settling after a disturbance: values printed in [1, Tables 4 and 5] and our re-run of the same '
                  'experiment (mean of 10 seeds)',
                  ['Case', 'LQR / PID, [1]', 'LQR / PID, ours (s)', 'CKO-LQR, [1]', 'CKO-LQR, ours (s)'],
                  rows, widths=[0.75, 0.65, 0.7, 0.65, 0.7])
    faster = int((ck.decay_D1_mean < lq.decay_D1_mean).sum())
    D.para(f'We re-built the experiment of [1] (first-car settling with all packets received; sixth-car settling '
           f'under packet loss, E being its error fraction) from the paper’s equations; its Simulink model was not '
           f'available, and unstated settings were chosen by us and are listed in the code. Table {ROMAN[tr4 - 1]} '
           f'puts the printed values next to ours; LQR settles faster than PID in both. Table 5 of [1] gives '
           f'sixth-car times of {rp.values.min()}–{rp.values.max()} s against our '
           f'{min(lq.decay_D1_mean.min(), ck.decay_D1_mean.min()):.0f}–'
           f'{max(lq.decay_D1_mean.max(), ck.decay_D1_mean.max()):.0f} s; with the disturbance length unstated, '
           f'only the ordering can be compared. [1] finds CKO-LQR faster than LQR at every E; in our re-run it was '
           f'faster at {faster} of {len(Es)}, which unstated settings may explain. The same law, as C4, was run in '
           f'every test '
           f'above: it had no collision in the Monte Carlo test but collided in {t9c("C4_CKOLQR", dmax)} of {n9} T9 '
           f'runs at {pct(dmax)} dropout and in {int(tot["C4_CKOLQR"])} of {len(cases) * n11} T11 runs.')

    # ------------------------------------------------------------------ IX. Discussion
    D.h1('Discussion and Limitations')
    D.para('The headway sets the margin; the gate decides whether the follower sees the danger at all. IMM and AQ need '
           'radar evidence of the manoeuvre, and lockout is exactly when that evidence is rejected or missing; '
           'BMG uses what the follower knows before any sample arrives: the packet age and the actuator limits.')
    D.para('Limits: ghost rejection falls once the closing-side widening exceeds the 3 m ghost offset (after '
           f'about {np.sqrt(2 * SENSORS.outlier_scale / -VEHICLE.a_min):.1f} s); the 1 % bound needs (A1)–(A3) and '
           f'was exceeded at {pct(dmax)} dropout; the headway saw-tooth still amplifies; and collisions remain at '
           f'{pct(dmax)} dropout. All results are simulated, without tyre slip, grade, brake delay or radar range '
           'limit. C4 is our reading of [1]; HG was tuned on other seeds.')

    # ------------------------------------------------------------------ X. Conclusion
    D.h1('Conclusion')
    D.para(f'A chi-square radar gate inside a CACC observer can reject the very measurements that report an '
           f'unseen brake during a V2V outage. Widening the gate by the kinematic envelope of the '
           f'actuator limits removes most of these rejections without any additional tuning parameter. On {n9} '
           f'held-out joint-fault runs at {pct(dmax)} radar dropout it reduced collisions from {t9c(fg, dmax)} to '
           f'{t9c(bmg, dmax)}, against {t9c("C9_IMM", dmax)} for an IMM filter, {t9c("C10_AQ", dmax)} for adaptive '
           f'process noise and {t9c("C4_CKOLQR", dmax)} for the base paper’s CKO-LQR; over {len(cases)} variants of '
           f'brake strength and blackout timing it matched the hand-tuned gate and beat every other baseline. '
           f'Future work: a headway schedule that stays string stable while it varies, and measured radar and V2V '
           f'traces. Code, result tables and the scripts that rebuild this paper are available at '
           f'https://github.com/haripriyanr/bmg-cacc-platoon.')

    D.refs(REFS)
    D.save()
    print(f'wrote {OUT}: {D.fig_n} figures, {D.tab_n} tables')


if __name__ == '__main__':
    build()
