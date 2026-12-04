
import statsmodels.formula.api as smf
from fractions import Fraction
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from variable_registry import *

EPV = 10
SIG = 0.05
N_BOOT = 2000      # student resamples used to judge each source of change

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

def _shapley_share(n0, h0, steps, n_samples=None, seed=0):
    """Shapley split of the change in a share (holders / people).

    n0, h0 : people and holders at the start.
    steps  : {name: (change in people, change in holders)}. Taking every step reaches the end.
    Returns (total change, {name: contribution}), both as proportions (not x100).
    """
    names = list(steps)

    def share(applied):
        people = n0 + sum(steps[k][0] for k in applied)
        holders = h0 + sum(steps[k][1] for k in applied)
        return holders / people

    total = share(names) - share(())

    if n_samples is None:                       # exact: every ordering of the steps
        orders = list(permutations(names))
    else:                                       # Monte Carlo with numpy random orders
        rng = np.random.default_rng(seed)
        orders = [tuple(np.array(names)[rng.permutation(len(names))]) for _ in range(n_samples)]

    contrib = dict.fromkeys(names, 0.0)
    for order in orders:
        applied = []
        for name in order:
            prior = share(applied)
            applied.append(name)
            contrib[name] += share(applied) - prior
    return total, {k: v / len(orders) for k, v in contrib.items()}


def shapley(df, after="spring", before="fall", n_samples=None, seed=0):
    """df: one row per student. before / after = 1/0 scholarship columns, NaN if not enrolled.
    Wide-format version. The time card uses decompose_semesters, which works from the long data."""
    sp, fa = df[before], df[after]
    dep  = sp.notna() & fa.isna()
    new  = sp.isna() & fa.notna()
    cont = sp.notna() & fa.notna()
    steps = {
        "depart":    (-dep.sum(), -sp[dep].sum()),
        "new":       (new.sum(), fa[new].sum()),
        "cont_gain": (0, ((sp == 0) & (fa == 1) & cont).sum()),
        "cont_loss": (0, -((sp == 1) & (fa == 0) & cont).sum()),
    }
    total, contrib = _shapley_share(sp.notna().sum(), sp[sp.notna()].sum(), steps, n_samples, seed)
    return total * 100, {k: v * 100 for k, v in contrib.items()}   # percentage points


def _is_before(a, b):
    """True if semester `a` comes before semester `b`."""
    return a != b and semesters_forward([a, b])[0] == a


def classify_students(filtered, everyone, y, later, earlier):
    """Sort students into the groups the decomposition needs.

    filtered : rows that pass the active filters (one row per student per semester)
    everyone : ALL rows, ALL semesters, NO filters, from the most complete data frame
               (needs 'Student ID', 'Semester', 'New Student')
    Returns (y_earlier, y_later, groups): the outcome by Student ID in each semester, and
    sets of Student IDs for 'depart', 'cont', 'new', 'returning', 'switched_in' and
    'switched_out'.

    A student is "in" a semester if they have a known outcome and pass the filters.
      switched  enrolled in BOTH semesters but passing the filters in only one of them, because
                their own characteristics changed (switched_in: only in `later`; switched_out:
                only in `earlier`). They are left out of every group and of both outcome series,
                so the breakdown is only about students who stayed on the same side of the
                filters.
      depart    in earlier, not in later (left school, or no known outcome in later)
      cont      in both
      new       in later only, and either
                  - first enrolled (New Student == 1) after `earlier`, up to and including `later`, or
                  - enrolled in `earlier` with an unknown outcome there
      returning in later only, but not new: not enrolled in `earlier`, and first enrolled in or
                before `earlier` (or before the data begins), so they came back after a gap
    """
    f_all = filtered[filtered["Semester"].isin([later, earlier])]
    pass_earlier = set(f_all.loc[f_all["Semester"] == earlier, "Student ID"])
    pass_later = set(f_all.loc[f_all["Semester"] == later, "Student ID"])
    f = f_all[f_all[y].notna()].drop_duplicates(subset=["Student ID", "Semester"])
    y0 = f[f["Semester"] == earlier].set_index("Student ID")[y]
    y1 = f[f["Semester"] == later].set_index("Student ID")[y]

    enrolled_earlier = set(everyone.loc[everyone["Semester"] == earlier, "Student ID"])
    enrolled_later = set(everyone.loc[everyone["Semester"] == later, "Student ID"])
    both = enrolled_earlier & enrolled_later
    switched_in = both & (pass_later - pass_earlier)
    switched_out = both & (pass_earlier - pass_later)
    left_out = list(switched_in | switched_out)
    y0, y1 = y0[~y0.index.isin(left_out)], y1[~y1.index.isin(left_out)]

    # Semester in which each student was first flagged as a New Student. Students who were
    # never flagged started before the data begins.
    seen = set(everyone["Semester"].dropna().unique()) | {earlier, later}
    rank = {s: i for i, s in enumerate(semesters_forward(list(seen)))}
    flagged = everyone[everyone["New Student"] == 1]
    first_rank = (flagged.assign(_r=flagged["Semester"].map(rank))
                         .groupby("Student ID")["_r"].min())
    started_since = set(first_rank[(first_rank > rank[earlier]) & (first_rank <= rank[later])].index)

    ids0, ids1 = set(y0.index), set(y1.index)
    entered = ids1 - ids0
    new = {i for i in entered if i in started_since or i in enrolled_earlier}
    groups = {"depart": ids0 - ids1, "cont": ids0 & ids1, "new": new, "returning": entered - new,
              "switched_in": switched_in, "switched_out": switched_out}
    return y0, y1, groups


def _steps_from_counts(k):
    """The five steps of the decomposition, {name: (change in people, change in holders)}, from
    the counts that decompose_semesters returns."""
    return {
        "depart":    (-k["n_depart_total"], -k["n_depart_with_scholarship"]),
        "new":       (k["n_new_total"], k["n_new_with_scholarship"]),
        "returning": (k["n_returning_total"], k["n_returning_with_scholarship"]),
        "cont_gain": (0, k["n_cont_gain"]),
        "cont_loss": (0, -k["n_cont_loss"]),
    }


def decompose_semesters(filtered, everyone, y, later, earlier, n_samples=None, seed=0):
    """Shapley decomposition of the change in the share with y == 1 from `earlier` to `later`.

    See classify_students for how the groups are defined. Five steps are shuffled:
    depart, new, returning, cont_gain (0 -> 1 among continuing) and cont_loss (1 -> 0).
    Returns {'error': ...} or a dict with
      total_pp, share_start, share_end : in percentage points / percent
      contrib_pp       : each step's contribution in percentage points (adds to total_pp)
      contrib_students : each step's effect on the NUMBER of students with y == 1
                         (adds to the change in that number; no averaging needed)
      counts           : the counts the text needs
    """
    if later == earlier:
        return {"error": "Pick two different semesters to compare."}
    if _is_before(later, earlier):
        return {"error": f"{later} is not after {earlier}. Pick the later semester first and the earlier one second."}
    y0, y1, g = classify_students(filtered, everyone, y, later, earlier)
    for sem, series in ((earlier, y0), (later, y1)):
        if series.empty:
            return {"error": f"No students with a known value are left in {sem} after filtering, "
                             "so the two semesters cannot be compared."}
    cont = sorted(g["cont"], key=str)
    if not cont:
        return {"error": f"No students are in both {earlier} and {later} after filtering, so the change "
                         "cannot be split into turnover and changes among continuing students."}

    def holders(series, ids):
        return int((series.loc[list(ids)] == 1).sum())

    c0, c1 = y0.loc[cont], y1.loc[cont]
    counts = {
        "n_students": len(y0.index.union(y1.index)),
        "n_switched": len(g["switched_in"]) + len(g["switched_out"]),
        "n_switched_in": len(g["switched_in"]),
        "n_switched_out": len(g["switched_out"]),
        "n_enrolled_start": len(y0),
        "n_enrolled_end": len(y1),
        "n_with_scholarship_start": holders(y0, y0.index),
        "n_with_scholarship_end": holders(y1, y1.index),
        "n_depart_total": len(g["depart"]),
        "n_depart_with_scholarship": holders(y0, g["depart"]),
        "n_new_total": len(g["new"]),
        "n_new_with_scholarship": holders(y1, g["new"]),
        "n_returning_total": len(g["returning"]),
        "n_returning_with_scholarship": holders(y1, g["returning"]),
        "n_prev_without_scholarship": int((c0 == 0).sum()),
        "n_cont_gain": int(((c0 == 0) & (c1 == 1)).sum()),
        "n_prev_with_scholarship": int((c0 == 1).sum()),
        "n_cont_loss": int(((c0 == 1) & (c1 == 0)).sum()),
    }
    k = counts
    steps = _steps_from_counts(k)
    total, contrib = _shapley_share(k["n_enrolled_start"], k["n_with_scholarship_start"], steps,
                                    n_samples, seed)
    return {
        "total_pp": total * 100,
        "share_start": k["n_with_scholarship_start"] / k["n_enrolled_start"] * 100,
        "share_end": k["n_with_scholarship_end"] / k["n_enrolled_end"] * 100,
        "contrib_pp": {name: v * 100 for name, v in contrib.items()},
        "contrib_students": {name: step[1] for name, step in steps.items()},
        "counts": counts,
    }


def shapley_significance(d, n_boot=N_BOOT, seed=0):
    """Is each source of change in decompose_semesters() different from zero?

    Resamples STUDENTS with replacement n_boot times. Every student sits in exactly one of ten
    groups (left / new / returning / continuing, with or without the outcome), so a resample is
    one multinomial draw of the ten group sizes. The Shapley split is redone on every draw.
    A source's p-value is twice the smaller share of draws on either side of zero.

    d : a successful result of decompose_semesters.
    Returns {'p': {name: p-value}, 'significant': {name: p < SIG}, 'ci': {name: (low, high)}},
    with the 95% intervals in percentage points, plus 'total_p', the p-value of the total change.
    Each of those three dicts also has a 'status' entry: the two groups of continuing students
    (gained and lost) taken together, which can be insignificant even when both are significant."""
    k = d["counts"]
    cells = np.array([
        k["n_depart_total"] - k["n_depart_with_scholarship"], k["n_depart_with_scholarship"],
        k["n_new_total"] - k["n_new_with_scholarship"], k["n_new_with_scholarship"],
        k["n_returning_total"] - k["n_returning_with_scholarship"], k["n_returning_with_scholarship"],
        k["n_prev_without_scholarship"] - k["n_cont_gain"], k["n_cont_gain"],    # continuing 0->0, 0->1
        k["n_cont_loss"], k["n_prev_with_scholarship"] - k["n_cont_loss"],       # continuing 1->0, 1->1
    ], dtype=float)
    draws = np.random.default_rng(seed).multinomial(
        int(cells.sum()), cells / cells.sum(), size=n_boot).T.astype(float)
    dep0, dep1, new0, new1, ret0, ret1, stay0, gain, loss, stay1 = draws
    dep, new, ret = dep0 + dep1, new0 + new1, ret0 + ret1
    people0 = dep + stay0 + gain + loss + stay1
    holders0 = dep1 + loss + stay1
    none = np.zeros(n_boot)
    steps = {"depart": (-dep, -dep1), "new": (new, new1), "returning": (ret, ret1),
             "cont_gain": (none, gain), "cont_loss": (none, -loss)}

    names = list(steps)
    orders = list(permutations(names))
    contrib = {n: np.zeros(n_boot) for n in names}
    with np.errstate(divide="ignore", invalid="ignore"):
        for order in orders:
            people, holders = people0.copy(), holders0.copy()
            prior = holders / people
            for name in order:
                people = people + steps[name][0]
                holders = holders + steps[name][1]
                now = holders / people
                contrib[name] += now - prior
                prior = now
    ok = np.all([np.isfinite(contrib[n]) for n in names], axis=0)   # drop draws with nobody left

    p, significant, ci = {}, {}, {}
    for name in names:
        b = np.round(contrib[name][ok] / len(orders) * 100, 10)
        if len(b) == 0:
            p[name], ci[name] = 1.0, (0.0, 0.0)
        else:
            p[name] = float(min(1.0, max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / (len(b) + 1))))
            ci[name] = tuple(float(x) for x in np.percentile(b, [2.5, 97.5]))
        significant[name] = p[name] < SIG

    def two_sided(b):
        return (1.0 if len(b) == 0 else
                float(min(1.0, max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / (len(b) + 1)))))

    b = np.round(sum(contrib[n] for n in names)[ok] / len(orders) * 100, 10)
    total_p = two_sided(b)
    b = np.round((contrib["cont_gain"] + contrib["cont_loss"])[ok] / len(orders) * 100, 10)
    p["status"] = two_sided(b)
    ci["status"] = ((0.0, 0.0) if len(b) == 0 else
                    tuple(float(x) for x in np.percentile(b, [2.5, 97.5])))
    significant["status"] = p["status"] < SIG
    return {"p": p, "significant": significant, "ci": ci, "total_p": total_p}


def turnover_benchmark(d, key, allowed=None):
    """Why a turnover group's contribution has the sign it has.

    A contribution is an average over the orders in which the five steps can be counted. In any
    one order, students leaving RAISE the share exactly when the leavers' rate is below the rate of
    the other students present at that point, and students arriving raise it exactly when the
    arrivals' rate is above the rate of the students already present (and the reverse for
    lowering). So a positive average means that in at least one order the comparison went that
    way, and a negative average means that in at least one order it went the other way.

    This finds the simplest such order: the fewest other steps counted first, and among those the
    widest gap between the two rates. With none counted first, the comparison is the plain one:
    leavers against the students who stayed, arrivals against everyone enrolled in the earlier
    semester.

    d   : a successful result of decompose_semesters (only 'counts' and 'contrib_pp' are used)
    key : 'depart', 'new' or 'returning'
    allowed : if given, only these other steps may be counted first (so that the text need not
              mention a source that is not significant). None allows all of them.
    Returns None when the contribution is zero, otherwise a dict with
      group_rate, other_rate : percent with the outcome in the group, and in the other students
      lower   : True if the group's rate is below the other students'
      raised  : True if the contribution is positive
      counted : the other steps counted first (in step order); empty for the plain comparison
    """
    contrib = d["contrib_pp"][key]
    if contrib == 0:
        return None
    k = d["counts"]
    steps = _steps_from_counts(k)
    n0, h0 = int(k["n_enrolled_start"]), int(k["n_with_scholarship_start"])
    leaving = key == "depart"
    people, holders = steps[key]
    t, n = (-int(people), -int(holders)) if leaving else (int(people), int(holders))
    if t <= 0:
        return None
    raised = contrib > 0
    lower = leaving == raised          # leavers raise the share if lower; arrivals if higher
    group = Fraction(n, t)
    others = [name for name in steps if name != key and (allowed is None or name in allowed)]
    for size in range(len(others) + 1):
        best = None
        for counted in combinations(others, size):
            p = n0 + sum(int(steps[c][0]) for c in counted)
            h = h0 + sum(int(steps[c][1]) for c in counted)
            if leaving:                 # the leavers are still counted in p and h
                p, h = p - t, h - n
            if p <= 0:
                continue
            rate = Fraction(h, p)
            gap = (rate - group) if lower else (group - rate)
            if gap > 0 and (best is None or gap > best[0]):
                best = (gap, rate, counted)
        if best:
            return {"group_rate": float(group) * 100, "other_rate": float(best[1]) * 100,
                    "lower": lower, "raised": raised, "counted": list(best[2])}
    return None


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

def logistic_regression(df, y, x, controls=None, reference=None, discrete_effects=False):
    """ df: filtered dataframe
        does y vary with x?
        discrete_effects: report the change in probability from switching a 0/1 variable on,
        instead of the smooth-slope approximation (used for the semester comparison) """

    # JUST SEMESTER results

    # controls and regressors
    controls = clean_controls(x, y, controls or [])
    one_value = [c for c in controls if df[c].nunique() < 2]
    if one_value:
        return {'error': f"{', '.join(one_value)} has only one value in the filtered data, "
                         "so it can't be adjusted for. Untick it or widen the filters."}    
    # Semester is adjusted for unless it is the variable being compared.
    multiple_semesters = len(df['Semester'].unique()) > 1
    controlling_semester = multiple_semesters and x != 'Semester'
    if controlling_semester:
        controls.append('Semester')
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
                                 + (f"Pick a different baseline group, such as: {', '.join(ok)}."
                                    if x != 'Semester' else
                                    "Choose a different semester to compare against, or widen the filters.")}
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
    if multiple_semesters:      # the same student can appear in several semesters
        results = model.fit(cov_type="cluster", cov_kwds={"groups": df["Student ID"]})
    else:
        results = model.fit(cov_type='HC3')
    margeff = results.get_margeff(at="overall", dummy=discrete_effects)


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

def semester_regression(df, y, later, earlier, controls=None, filters=(), constant=()):
    """Does y differ between two semesters? Same model and checks as the analysis card's
    logistic_regression, with Semester as x and `earlier` as the baseline. Standard errors are
    clustered by student (the same student can be in both semesters), and the effect is the exact
    change in probability from `earlier` to `later`, so with no controls it equals the raw
    difference in shares."""
    if later == earlier:
        return {'error': 'Pick two different semesters to compare.'}
    if _is_before(later, earlier):
        return {'error': f"{later} is not after {earlier}. Pick the later semester first and the earlier one second."}
    controls = clean_controls('Semester', y, controls or [], filters, constant)
    df = df[df['Semester'].isin([later, earlier])]
    df = df.dropna(subset=['Semester', y, 'Student ID'] + controls)
    missing = [s for s in (earlier, later) if s not in set(df['Semester'])]
    if missing:
        return {'error': f"No students with known values are left in {' or '.join(missing)} after "
                         "filtering, so the two semesters cannot be compared."}
    return logistic_regression(df, y, 'Semester', controls=controls, reference=earlier,
                               discrete_effects=True)

def mixedlm_trends(df, y, controls=None):
    model = smf.mixedlm(
        f'Q("{y}") ~ C(Semester)',
        data=df,
        groups=df["Student ID"]
    )

    result = model.fit()

    return result

# TODO how to handle sparsity