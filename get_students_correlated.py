import numpy as np
import pandas as pd

CHAPTERS = ['Ch 31', 'Ch 33', 'Ch 33 Partial', 'Ch 1606', 'Ch 35']
CHAPTER_P = [0.10, 0.45, 0.10, 0.12, 0.23]
DEGREES = ['Bachelors', 'Associates', 'Graduate student']

DEGREE_P = {
    'Veteran':                     [0.55, 0.20, 0.25],
    'Family Member':               [0.70, 0.20, 0.10],
    'National Guard and Reserves': [0.60, 0.30, 0.10],
}
P_FULL_TIME = {'Bachelors': 0.80, 'Associates': 0.60, 'Graduate student': 0.40}
P_ONLINE    = {'Bachelors': 0.25, 'Associates': 0.30, 'Graduate student': 0.55}
BASE_TUITION = {'Bachelors': 4200, 'Associates': 3000, 'Graduate student': 5200}
FLAT_VA = {'Ch 1606': 1800, 'Ch 35': 6800}

# ----------------------------------------------------------------------
# Log-odds coefficients. THESE CONTROL THE CORRELATIONS.
# Bigger |value| = stronger link. Positive = more likely to receive.
#   ch31 / ch33_full / ch33_partial / ch1606 / ch35 : chapter dummies
#   transfer33 : Ch 33 student who is a Family Member (transferred entitlement)
#   part_time, online : 0/1
#   tuition_z  : tuition in standard deviations above/below the mean
#   pct_gap    : 1 - Percentage (0 for everyone except Ch 33 Partial)
#   need       : hidden "financial need" factor shared by all aid types
# ----------------------------------------------------------------------
COEF = {
    'pell': dict(intercept=-0.4, ch31=-1.8, ch33_full=-1.4, ch33_partial=0.3,
                 ch1606=0.6, ch35=1.3, transfer33=1.1, part_time=-1.0,
                 online=-0.6, tuition_z=0.7, pct_gap=1.5, need=0.9),
    'loan': dict(intercept=-0.7, ch31=-2.3, ch33_full=-1.6, ch33_partial=0.4,
                 ch1606=0.6, ch35=0.5, transfer33=0.5, part_time=-1.3,
                 online=-0.3, tuition_z=1.0, pct_gap=2.5, need=0.9),
    'tf_sch': dict(intercept=-1.2, ch31=-1.6, ch33_full=-0.9, ch33_partial=0.2,
                   ch1606=0.3, ch35=0.4, transfer33=0.2, part_time=-0.8,
                   online=-0.7, tuition_z=0.6, pct_gap=1.0, need=0.5),
    'un_sch': dict(intercept=-1.0, ch31=-1.6, ch33_full=-0.9, ch33_partial=0.2,
                   ch1606=0.3, ch35=0.4, transfer33=0.2, part_time=-0.8,
                   online=-0.7, tuition_z=0.6, pct_gap=1.0, need=0.5),
}
NEED_NOISE = 1.0     # sd of hidden need; 0 removes aid-to-aid correlation


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def get_students(last_sem, from_last, new, seed=None, persistence=0.80):
    rng = np.random.default_rng(seed)
    if from_last > len(last_sem):
        raise ValueError("from_last is larger than last_sem.")

    returning_raw = last_sem.sample(
        from_last, random_state=int(rng.integers(2**31 - 1))).copy()

    def carry(col, fresh, p=persistence):
        out = np.asarray(fresh, dtype=object).copy()
        if col in returning_raw.columns and from_last > 0:
            prev = returning_raw[col].to_numpy(dtype=object)
            keep = (rng.random(from_last) < p) & pd.notna(prev)
            out[new:] = np.where(keep, prev, out[new:])
        return out

    def bern(p):
        return (rng.random(len(p)) < np.clip(p, 0, 1)).astype(int)

    # ---------------- 1. Identity ----------------
    existing_ids = last_sem['Student ID'].dropna().astype('int64').to_numpy()
    pool = np.setdiff1d(np.arange(791_000_000, 792_000_000), existing_ids)
    if new > len(pool):
        raise ValueError("Not enough unique IDs available.")
    new_student_ids = rng.permutation(pool)[:new]

    chapter_new = rng.choice(CHAPTERS, size=new, p=CHAPTER_P)
    pct_new = np.ones(new)
    partial = chapter_new == 'Ch 33 Partial'
    pct_new[partial] = rng.choice([0.9, 0.8, 0.7, 0.6, 0.5], size=partial.sum())

    ch33_new = np.isin(chapter_new, ['Ch 33', 'Ch 33 Partial'])
    broad_new = np.full(new, 'Veteran', dtype=object)
    broad_new[chapter_new == 'Ch 1606'] = 'National Guard and Reserves'
    broad_new[chapter_new == 'Ch 35'] = 'Family Member'
    broad_new[ch33_new] = rng.choice(['Veteran', 'Family Member'],
                                     size=ch33_new.sum(), p=[0.75, 0.25])

    new_df = pd.DataFrame({'Student ID': new_student_ids, 'Chapter': chapter_new,
                           'Percentage': pct_new, 'Broad Type': broad_new})
    ret_df = returning_raw[['Student ID', 'Chapter', 'Percentage', 'Broad Type']]
    students = pd.concat([new_df, ret_df], ignore_index=True)
    num = len(students)

    chapter = students['Chapter'].to_numpy()
    pct = students['Percentage'].fillna(1).to_numpy(dtype=float)
    broad = students['Broad Type'].fillna('Veteran').to_numpy(dtype=object)
    students['Broad Type'] = broad

    is_31 = chapter == 'Ch 31'
    is_33 = np.isin(chapter, ['Ch 33', 'Ch 33 Partial'])
    is_33_partial = chapter == 'Ch 33 Partial'
    is_1606 = chapter == 'Ch 1606'
    is_35 = chapter == 'Ch 35'
    transfer33 = is_33 & (broad == 'Family Member')   # transferred Ch 33 entitlement

    degree_fresh = np.empty(num, dtype=object)
    for b in np.unique(broad):
        m = broad == b
        degree_fresh[m] = rng.choice(DEGREES, size=m.sum(),
                                     p=DEGREE_P.get(b, DEGREE_P['Veteran']))
    degree = carry('Degree Type', degree_fresh, p=0.95)
    students['Degree Type'] = degree
    is_grad = degree == 'Graduate student'

    # ---------------- 2. Enrollment ----------------
    p_full = pd.Series(degree).map(P_FULL_TIME).to_numpy(dtype=float) + np.where(is_31, 0.10, 0)
    full_fresh = np.where(bern(p_full) == 1, 'Full time', 'Part time')
    full_time = carry('Full or Part Time', full_fresh) == 'Full time'
    students['Full or Part Time'] = np.where(full_time, 'Full time', 'Part time')

    p_online = pd.Series(degree).map(P_ONLINE).to_numpy(dtype=float) + np.where(~full_time, 0.15, 0)
    online_fresh = np.where(bern(p_online) == 1, 'Y', 'N')
    online = carry('Online', online_fresh) == 'Y'
    students['Online'] = np.where(online, 'Y', 'N')

    students['NGTW'] = carry('NGTW', bern(np.where(is_1606, 0.60, 0.0))).astype(bool) & is_1606
    load = np.where(full_time, 1.0, 0.5)

    # ---------------- 3. Tuition ----------------
    tuition = (pd.Series(degree).map(BASE_TUITION).to_numpy(dtype=float)
               * np.where(full_time, 1.0, rng.uniform(0.40, 0.60, num))
               * np.where(online, 0.92, 1.0)
               * rng.lognormal(0, 0.08, num)).round(2)
    students['Tuition and Fees'] = tuition
    tuition_z = (tuition - tuition.mean()) / (tuition.std() or 1.0)

    # ---------------- 4. VA benefits ----------------
    va = np.zeros(num)
    va[is_31] = tuition[is_31] * rng.uniform(0.95, 1.00, is_31.sum())
    va[is_33] = tuition[is_33] * pct[is_33] * rng.uniform(0.85, 1.00, is_33.sum())
    for ch, amt in FLAT_VA.items():
        m = chapter == ch
        va[m] = amt * load[m] * rng.uniform(0.95, 1.05, m.sum())
    va = va.round(2)

    va_housing = np.zeros(num)
    va_housing[is_33] = (pct[is_33] * rng.uniform(5000, 8000, is_33.sum())
                         * load[is_33] * np.where(online[is_33], 0.5, 1.0))
    va_housing[is_31] = rng.uniform(3000, 6000, is_31.sum()) * load[is_31]

    living = (rng.uniform(9000, 13000, num) * np.where(full_time, 1.0, 0.6)
              * np.where(online, 0.85, 1.0))

    # ---------------- 5. Aid probabilities (logistic) ----------------
    feats = dict(
        ch31=is_31, ch33_full=is_33 & ~is_33_partial, ch33_partial=is_33_partial,
        ch1606=is_1606, ch35=is_35, transfer33=transfer33,
        part_time=~full_time, online=online,
        tuition_z=tuition_z, pct_gap=1 - pct,
    )
    # hidden need factor shared by all aid types (redrawn each semester)
    feats['need'] = rng.normal(0, NEED_NOISE, num)

    def prob(name):
        c = COEF[name]
        z = np.full(num, c['intercept'], dtype=float)
        for k, v in feats.items():
            z += c.get(k, 0.0) * np.asarray(v, dtype=float)
        return _sigmoid(z)

    p_pell = np.where(is_grad, 0.0, prob('pell'))           # grads ineligible
    p_loan = prob('loan')
    p_tf = prob('tf_sch')
    p_un = prob('un_sch')
    p_ta = np.where(is_1606, 0.35 + np.where(online, 0.10, 0), 0.0)
    p_ship = (0.35 + np.where(is_grad, 0.10, 0) - np.where(online, 0.20, 0)
              - np.where(~full_time, 0.15, 0))

    has_pell = carry('Has pell', bern(p_pell)).astype(int) * (~is_grad)
    has_loan = carry('Has loan', bern(p_loan)).astype(int)
    has_ta = carry('Has ta', bern(p_ta)).astype(int) * is_1606
    has_tf = carry('Has t&f sch', bern(p_tf)).astype(int)
    has_un = carry('Has un sch', bern(p_un)).astype(int)
    has_ship = carry('Has Student Health Insurance Plan', bern(p_ship)).astype(int)

    # ---------------- 6. Amounts (scale with tuition / load / gap) ----------------
    remaining_tf = np.maximum(tuition - va, 0)

    # scholarships: a share of tuition, so higher tuition -> larger award
    tf_res = np.where(has_tf == 1,
                      np.minimum(np.maximum(remaining_tf, 0.25 * tuition),
                                 tuition * rng.uniform(0.10, 0.60, num)), 0)
    remaining_tf = np.maximum(remaining_tf - tf_res, 0)
    un_sch = np.where(has_un == 1, tuition * rng.uniform(0.10, 0.50, num), 0)
    ta = np.where(has_ta == 1,
                  np.minimum(np.maximum(remaining_tf, 0.2 * tuition),
                             rng.uniform(750, 2250, num) * load), 0)
    pell = np.where(has_pell == 1, rng.uniform(1500, 3700, num) * load, 0)

    # loans fill the remaining gap (tuition + part of living costs)
    gap = np.maximum(tuition - va - tf_res - un_sch - ta - pell, 0) + 0.4 * living
    loan_cap = np.where(is_grad, 10000, 5500) * load
    loan = np.where(has_loan == 1,
                    np.minimum(loan_cap, gap * rng.uniform(0.4, 0.9, num)), 0)

    students['Scholarship, T&F Restricted'] = tf_res.round(2)
    students['Scholarship, T&F Unrestricted'] = un_sch.round(2)
    students['Army Tuition Assistance'] = ta.round(2)
    students['Pell Grant'] = pell.round(2)
    students['Loan'] = loan.round(2)

    students['Has t&f sch'] = (tf_res > 0).astype(int)
    students['Has un sch'] = (un_sch > 0).astype(int)
    students['Has ta'] = (ta > 0).astype(int)
    students['Has pell'] = (pell > 0).astype(int)
    students['Has loan'] = (loan > 0).astype(int)
    students['Has Student Health Insurance Plan'] = has_ship

    # ---------------- 7. Derived totals ----------------
    aid = tf_res + un_sch + ta + pell + loan
    students['Total Va Benefits'] = va
    students['Aid + Scholarships'] = aid.round(2)
    students['T&F - VA Benefits'] = np.maximum(tuition - va, 0).round(2)
    students['T&F Not Covered'] = np.maximum(tuition - va - aid, 0).round(2)
    students['Cost Of Attendance Not Covered'] = np.maximum(
        tuition + living - va - va_housing - aid, 0).round(2)

    return students.fillna(0)
