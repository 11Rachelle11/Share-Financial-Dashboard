
import statsmodels.formula.api as smf
from patsy.contrasts import Treatment
from statsmodels.tools.tools import add_constant
from statsmodels.stats.outliers_influence import variance_inflation_factor

import numpy as np
import pandas as pd

from variable_registry import *

EPV = 10
SIG = 0.05

def available_controls(x, y, filters=(), constant=()):
    """Controls the user may pick: not the outcome or x, not collinear with x or y,
    not blocked by an active filter, and not left with a single value by the filters."""
    return [c for c in CONTROL_CHOICES
            if c not in {x, y, *constant}
            and all({c, v} not in COLINEAR for v in (x, y))
            and all({c, f} not in NO_FILTER_PAIRS for f in filters)]

def clean_controls(x, y, selected, filters=(), constant=()):
    """Keep only selected controls that are still valid. Returns a fresh list."""
    allowed = available_controls(x, y, filters, constant)
    return [c for c in selected if c in allowed]

def n_params(df, regressors):
    """Number of coefficients the model will fit, excluding the intercept."""
    return sum(df[r].dropna().nunique() - 1 if r in DEFAULT_CATEGORICALS else 1
               for r in regressors)

def VIF(dataframe, fields, cat_fields):
    """
    Generalized VIF (Fox & Monette, 1992).
    fields:     numeric / 0-1 columns (each is a one-column term)
    cat_fields: categorical columns (each becomes a block of dummies, one term)
    """
    df = dataframe[list(fields) + list(cat_fields)].dropna()

    # build one block of columns per term
    blocks = {f: df[[f]].astype(float) for f in fields}
    for f in cat_fields:
        blocks[f] = pd.get_dummies(df[f], prefix=f, drop_first=True).astype(float)

    X = pd.concat(blocks.values(), axis=1)
    R = X.corr().values                      # correlation matrix of all predictors (no constant)

    def logdet(M):
        if M.size == 0:
            return 0.0
        sign, val = np.linalg.slogdet(M)
        return val if sign > 0 else np.inf   # singular / non-PD -> treat as perfect collinearity

    logdet_R = logdet(R)

    rows, start = [], 0
    for term, block in blocks.items():
        k = block.shape[1]
        idx = np.arange(start, start + k)
        rest = np.setdiff1d(np.arange(R.shape[0]), idx)
        start += k

        log_g = logdet(R[np.ix_(idx, idx)]) + logdet(R[np.ix_(rest, rest)]) - logdet_R
        g = np.exp(log_g) if np.isfinite(log_g) else np.inf
        adj = g ** (1 / (2 * k))
        rows.append({'Term': term, 'df': k, 'GVIF': g,
                     'GVIF^(1/(2*df))': adj,
                     'VIF-equivalent': adj ** 2})

    return pd.DataFrame(rows)

MIN_LEVEL_COUNT = 5

def sparse_levels(df, y, col, min_count=MIN_LEVEL_COUNT):
    """Levels of `col` with fewer than min_count events or non-events, with their counts."""
    g = df.groupby(col)[y].agg(events='sum', n='count')
    g['non_events'] = g['n'] - g['events']
    return g[(g['events'] < min_count) | (g['non_events'] < min_count)]

def pick_reference(df, col, y=None, preferred=None):
    """Reference level for a categorical: `preferred` if it's in the data, otherwise
    the first level from DEFAULT_CATEGORICALS[col] that is present.
    If y is given, levels too sparse to be a baseline are skipped when possible.
    Falls back to the first level alphabetically if none of the priorities are present."""
    levels = set(df[col].dropna().unique())
    candidates = ([preferred] if preferred is not None else []) + DEFAULT_CATEGORICALS.get(col, [])
    present = [c for c in candidates if c in levels]
    if y is not None:
        sparse = set(sparse_levels(df, y, col).index)
        usable = [c for c in present if c not in sparse]
        if usable:
            return usable[0]
    if present:
        return present[0]
    return sorted(levels, key=str)[0]

# TODO ta and ngtw should only pop up when looking at 1606s, right? or I could interact them with 1606s

# TODO include analysis notes to keep in mind for users, as things come up

def logistic_regression(df, y, x, controls=None, reference=None):
    """ df: filtered dataframe
        does y vary with x? """

    # JUST SEMESTER results

    # controls and regressors
    controls = clean_controls(x, y, controls or [])
    one_value = [c for c in controls if df[c].nunique() < 2]
    if one_value:
        return {'error': f"{', '.join(one_value)} has only one value in the filtered data, "
                         "so it can't be adjusted for. Untick it or widen the filters."}    
    controlling_semester = False
    if len(df['Semester'].unique()) > 1:
        controls.append('Semester')
        controlling_semester = True
    regressors = [x] + controls
    categorical_regressors = [r for r in regressors if r in DEFAULT_CATEGORICALS.keys()]
    non_categorical_regressors = [r for r in regressors if r not in DEFAULT_CATEGORICALS.keys()]
    x_categorical = x in categorical_regressors

    # degenerate outcome: nobody (or everybody) has it
    n = int(df[y].count())
    events = int(df[y].sum())
    if n == 0:
        return {'error': 'No students are left after filtering. Widen the filters or the semester range.'}
    if events == 0:
        return {'error': 'Only students who do not have the outcome are left after filtering, '
                         'so there is nothing to compare. Widen the filters or the semester range.'}
    if events == n:
        return {'error': 'Only students who have the outcome are left after filtering, '
                         'so there is nothing to compare. Widen the filters or the semester range.'}

    # x: the user's pick if it's in the data, else the priority list.
    # Controls: the user can't change their baseline, so also skip sparse levels.
    refs = {c: pick_reference(df, c, preferred=reference) if c == x
               else pick_reference(df, c, y=y)
            for c in categorical_regressors}

    # sparse reference check
    for c in categorical_regressors:
        low = sparse_levels(df, y, c)
        if low.empty:
            continue
        can_untick = c != x and c not in ALWAYS_CONTROLS
        levels = df[c].dropna().unique()
        if len(low) == len(levels):
            return {'error': f"Every {c} group has fewer than {MIN_LEVEL_COUNT} students with or "
                             f"without the outcome, so no comparison is reliable. Widen the filters "
                             f"or the semester range."
                             + (f" You can also untick {c} as a control." if can_untick else "")}
        ref = refs[c]
        if ref in low.index:
            ok = [str(l) for l in levels if l not in low.index]
            if c == x:
                return {'error': f"The baseline group '{ref}' has too few students with or without "
                                 f"the outcome ({int(low.loc[ref, 'events'])} with, "
                                 f"{int(low.loc[ref, 'non_events'])} without) to compare against. "
                                 f"Pick a different baseline group, such as: {', '.join(ok)}."}
            return {'error': f"The baseline group for {c} ('{ref}') has too few students with or "
                             f"without the outcome, and it can't be changed for controls. "
                             f"Untick {c} or widen the filters."}

    # EPV test: the rarer outcome is the limiting count, and each coefficient counts
    events = int(df[y].sum())
    limiting = min(events, int(df[y].count()) - events)
    k = n_params(df, regressors)
    if limiting < EPV * k:
        tickable = [c for c in controls if c not in ALWAYS_CONTROLS]
        fix = ("Untick some controls or widen the filters." if tickable
               else "Widen the filters or the semester range.")
        return {'error': f"Not enough students for this many adjustments. The model fits {k} "
                         f"coefficients and needs at least {EPV * k} students in the rarer outcome "
                         f"group ({EPV} per coefficient), but only {limiting} are available. {fix}"}

    # multi-collinearity test
    vif = VIF(df, non_categorical_regressors, categorical_regressors).set_index('Term')
    if vif.loc[x]['VIF-equivalent'] > 5:
        return {'error': 'variables are too correlated'}

    # regression
    if len(non_categorical_regressors) > 0 and len(categorical_regressors) > 0: joining_plus = ' + '
    else: joining_plus = ''
    formula = (f'Q("{y}") ~ ' 
        + ' + '.join([f'Q("{r}")' for r in non_categorical_regressors]) 
        + joining_plus 
        + ' + '.join([f'C(Q("{r}"), Treatment(reference="{refs[r]}"))' for r in categorical_regressors])
    )
    model = smf.logit(formula, data=df)
    if controlling_semester:
        results = model.fit(cov_type="cluster", cov_kwds={"groups": df["Student ID"]})
    else:
        results = model.fit(cov_type='HC3')
    margeff = results.get_margeff(at="overall")


    # pairwise comparisons
    pairwise_similarities = []
    if x in categorical_regressors:
        x_reg = [c for c in df[x].unique() if c != refs[x]]
        for d1 in range(len(x_reg)):
            for d2 in range(d1+1, len(x_reg)):
                hypothesis = (f'C(Q("{x}"), Treatment(reference="{refs[x]}"))[T.{x_reg[d1]}] '
                              f'- C(Q("{x}"), Treatment(reference="{refs[x]}"))[T.{x_reg[d2]}]')
                wald_result = results.wald_test(hypothesis)
                if wald_result.pvalue > 0.05:
                    pairwise_similarities.append((x_reg[d1], x_reg[d2], wald_result.pvalue))
    return {
        'pseudo R-squared': results.prsquared,
        'marginal effects': margeff,
        'pairwise similarities': pairwise_similarities,
        'regressors': regressors,
        'reference': refs.get(x) if x_categorical else None,   # NEW
        'n': int(results.nobs),
    }

def mixedlm_trends(df, y, controls=None):
    model = smf.mixedlm(
        f'Q("{y}") ~ C(Semester)',
        data=df,
        groups=df["Student ID"]
    )

    result = model.fit()

    return result

# TODO how to handle sparsity