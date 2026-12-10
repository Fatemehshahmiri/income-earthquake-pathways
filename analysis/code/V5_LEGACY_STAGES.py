"""v4 stages re-run under the v5 treatment (SPEC_v5.md, D1-D2)."""
import os, sys
os.environ.setdefault('EQ_OUT', os.path.join(os.path.dirname(__file__), '..', 'out_legacy_hc3_unused'))
import EARTHQUAKE_ANALYSIS as E
E.T = 'ln_gdp_pc'
E.HZ = E.HZ + ['ln_pop']
import CAUSAL_METHODS as C
import ROBUSTNESS_EXTRA as R
STAGES = {'01': E.stage_01, '02': E.stage_02, '03': E.stage_03, '04': E.stage_04,
          '05': E.stage_05, '10': E.stage_10, '11': E.stage_11, '12': E.stage_12,
          '13': E.stage_13, '15': E.stage_15, '14': E.stage_14, 'C2': C.stage_C2, 'C3': C.stage_C3, 'S1': R.stage_S1}
if __name__ == '__main__':
    want = sys.argv[1:] or [k for k in STAGES if k != '14']
    M, U, D = E.load()
    ctx = dict(M=M, U=U, D=D, stage01=dict(N=len(D), G=int(D.ISO3.nunique())))
    ctx['adopt'], ctx['AD'] = E.adoption_years(M, D)
    ctx['d'] = D
    for k in want:
        STAGES[k](ctx)
