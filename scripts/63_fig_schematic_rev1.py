"""Revision 1, Minor comment 6: Fig. 2 with a separate symbol psi = 45 deg for the test time rotation step, so that
phi denotes only the random augmentation angle. Runs fig_rev6.fig_axis_schematic with the panel (c) labels changed.
Output: paper_mnras_ac/revision1/figures/axis_schematic.pdf"""
import pathlib, sys, inspect, importlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'scripts'))
fr = importlib.import_module('fig_rev6')
src = inspect.getsource(fr.fig_axis_schematic)
reps = [("'image\\nrotated\\nby $k\\\\phi$'", "'image\\nrotated\\nby $k\\\\psi$'"),
        ("'rotate\\nback by\\n$-k\\\\phi$'", "'rotate\\nback by\\n$-k\\\\psi$'"),
        ("'prediction is the mean over 8 rotations\\n'", "'prediction is the mean over 8 rotations, $\\\\psi = 45^\\\\circ$\\n'")]
for a, b in reps:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
fr.OUT = ROOT / 'paper_mnras_ac' / 'revision1' / 'figures'
exec(src, fr.__dict__); fr.fig_axis_schematic()
print('written', fr.OUT / 'axis_schematic.pdf')
