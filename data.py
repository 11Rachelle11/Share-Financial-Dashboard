import pandas as pd
from variable_registry import (
    choices_for,
    filter_cols,
    ordered_levels_for,
    semesters_backward,
    semesters_forward,
    sort_semesters,
    value_labels_for,
)

fake = "fake_"

all_data = pd.read_csv(fake + "data_files/all_data.csv", index_col=0)
rdata = pd.read_csv(fake + "data_files/rdata.csv", index_col=0)
known = pd.read_csv(fake + "data_files/known.csv", index_col=0)
bach_ass_grad = pd.read_csv(fake + "data_files/bach_ass_grad.csv", index_col=0)

need_known = [
    "Online",
    "Part Time",
    "Broad Type",
    "Transfer Ch 33",
    "Veteran Ch 33",
    "Transfer Ch 33 Partial",
    "Transfer Ch 33 All",
    "Extra Credits",
]
need_bach_ass_grad = ["Degree Type"]

# Semesters ordered using the Semester VariableSpec (forward) and helper for reverse order.
semesters = ordered_levels_for("Semester", all_data["Semester"].dropna().unique().tolist())
semesters_rev = semesters_backward(semesters)

# Fields the table shows, in display order (after the question's own columns).
# The Has/No outcome columns are left out on purpose: RAW_COLUMN shows the amount instead.
TABLE_FIELDS = [
    "Student ID",
    "Last",
    "First",
    "Chapter",
    "Percentage",
    "Broad Type",
    "Degree Type",
    "Online",
    "Part Time",
    "Tuition and Fees",
    "Total Scholarship",
    "Scholarship, T&F Unrestricted",
    "Pell Grant",
    "Loan",
    "T&F Not Covered",
    "Credits",
]

# The amount behind each Has/No outcome. The table shows this instead of the 0/1 column.
RAW_COLUMN = {
    "Has Scholarship": "Total Scholarship",
    "Has Scholarship, T&F Unrestricted": "Scholarship, T&F Unrestricted",
    "Has Pell Grant": "Pell Grant",
    "Has Loan": "Loan",
}


def source_frame(cols):
    # Temporary while waiting for complete dataset: smallest frame that has all these columns.
    if any(c in need_bach_ass_grad for c in cols):
        return bach_ass_grad
    if any(c in need_known for c in cols):
        return known
    return rdata


# Spec-driven filter list and choice labels.
FILTERS = filter_cols()
FILTER_CHOICES = {
    col: choices_for(col, df=source_frame([col]))
    for col in FILTERS
}

def col_is_new(df, col):

    def ordered_levels_for_semester(semesters):
        return ordered_levels_for('Semester', semesters)

    first_sem = df[df[col] == 1].groupby('Student ID')['Semester'].apply(ordered_levels_for_semester).str[0].reset_index().rename(columns={'Semester': 'First ' + col + ' Semester'})
    df = pd.merge(df, first_sem, how='left', on='Student ID')
    df['Newly ' + col] = (df['Semester'] == df['First ' + col + ' Semester']).astype(int)
    return df[['Student ID', 'Newly ' + col, 'First ' + col + ' Semester']].sort_values('Student ID')