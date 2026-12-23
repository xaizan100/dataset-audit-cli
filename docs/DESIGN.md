# Design notes

## Shape
`load.py` reads a file and decides each column's kind (number, date or text). `audit.py` builds one
`Context` and passes it to the checks. Each check returns `Finding`s, and `report.py` renders them.
Checks don't print, and reports don't calculate, so each side can be tested alone.

## Leakage
**Score every column alone, out of fold.** Each column is grouped (20 quantile bins for busy numbers,
otherwise distinct values), and each row is predicted from the target mean of its group in the other
four folds. In-sample means would give every unique ID a perfect score. The result is an AUC, or R²
for regression. The raw ordering of a numeric column is scored too, because bins can blur a
sharp cut-off.

**Then look at individual values.** Overall scores hide partial leaks. In AI4I, the heat-failure flag
`HDF` is always right when set, but it covers only 34% of failures, so its AUC is 0.67, lower than an
honest sensor reading such as torque. The second check asks whether any value with 20 or more
rows goes with one minority class at least 98% of the time. A Wilson lower bound of 0.8 guards
against luck. It's high severity when those values cover a quarter of the class.

**Then sums.** For a numeric target, least squares on all numeric columns. If the fit is essentially
exact, columns are dropped one by one while it stays exact, which leaves the parts of the sum.

**Missing is a value.** A cancellation date that's only filled in for customers who left is a leak
through its gaps, so gaps get their own group.

## Shift
PSI over deciles of the training file. PSI is above zero even when nothing changed, and more so in
small files, so a column is reported only if it passes the threshold **and** the level that noise
could reach: `(1/n + 1/m) * (d + 3 * sqrt(2d))` for `d + 1` groups, which is the mean plus three
standard deviations of its approximate distribution. A test simulates this.

Dates are compared by range, because any time-based split "shifts" the date.

## Choices
- **No scikit-learn.** The tool needs AUC, folds and target means, which are a few lines of NumPy
  each. That keeps the install small. The AUC is tested against counting every pair.
- **Findings give advice, not verdicts.** The wording is "looks like" and "ask when this is
  recorded", because the statistics can't tell a leak from a good feature.
- **Names and values are untrusted.** A column can be called `<script>` or `[red]`. The HTML is
  autoescaped and the terminal never parses markup from data. Both are tested.
- **Unknown config keys are errors**, so a typo can't silently leave a threshold unchanged.
- **IDs are only guessed when it's fairly clear**: nearly unique text without spaces, a row counter,
  or unique whole numbers with a name such as `customer_id`. Unique salaries aren't IDs.

## Validation
`scripts/validate_detectors.py` plants leaks and shifts of different strengths and counts what's
found. The thresholds were set before it was first run and weren't changed afterwards. The clean
datasets are simple by design, so expect more false alarms on real data.

## Not done
- Leaks spread across several columns, other than exact sums. A shallow tree on pairs would be next.
- Multivariate shift. Training a classifier to tell train from test would catch it.
- Grouped data, such as the same customer in both files under different rows.
