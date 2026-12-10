"""Shared figure style: Springer widths (84/129/174 mm), 8 pt Arial-metric lettering, no in-figure titles."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.text
from PIL import Image
import matplotlib.pyplot as plt

MM = 1 / 25.4
W1, W15, W2 = 84 * MM, 129 * MM, 174 * MM
INK, MUTED, GRID, LIGHT = '#0b0b0b', '#52514e', '#e6e6e3', '#8a8985'
RAMP = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
NODATA, OCEAN = '#e9e9e6', '#f6f8fa'
EXPO, REG, DIRECT, TOTAL = '#eb6834', '#1c5cab', '#a3a29d', '#3a3936'
FS = 8
OUTF = os.environ.get('EQ_FIGOUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'out', 'figures'))

plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS,
    'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'legend.title_fontsize': FS,
    'axes.linewidth': 0.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.facecolor': 'white'})


def panel(ax, letter, x=-0.02, y=1.0, ha='right', va='bottom'):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va=va, ha=ha)


def audit(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    sizes = sorted({round(t.get_fontsize(), 1) for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip() and t.get_window_extent(r).width > 0})
    odd = [(t.get_text()[:30], round(t.get_fontsize(), 1)) for t in fig.findobj(matplotlib.text.Text)
           if t.get_visible() and t.get_text().strip() and t.get_fontsize() not in (FS, 10)]
    if odd:
        print('  off-size text:', odd[:8])
    tb, fb = fig.get_tightbbox(r), fig.bbox_inches
    inside = tb.x0 >= -0.01 and tb.y0 >= -0.01 and tb.x1 <= fb.x1 + 0.01 and tb.y1 <= fb.y1 + 0.01
    w, h = fig.get_size_inches() * 25.4
    line = '%-26s %5.1f x %5.1f mm  font sizes %s  content inside canvas: %s' % (name, w, h, sizes, inside)
    print(line)
    with open(os.path.join(OUTF, 'figure_audit.txt'), 'a') as f:
        f.write(line + '\n')


def save(fig, out, name, number, manual=False):
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, 'submission'), exist_ok=True)
    if not manual:
        fig.tight_layout(pad=0.3)
    audit(fig, name)
    for ext, dpi in (('png', 600), ('pdf', None), ('eps', None)):
        fig.savefig(os.path.join(out, '%s.%s' % (name, ext)), dpi=dpi)
    fig.savefig(os.path.join(out, 'submission', 'Fig%d.eps' % number))
    tif = os.path.join(out, 'submission', 'Fig%d.tif' % number)
    fig.savefig(tif, dpi=600)
    Image.open(tif).convert('RGB').save(tif, compression='tiff_lzw', dpi=(600, 600))
    plt.close(fig)
