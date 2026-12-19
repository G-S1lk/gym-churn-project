"""
Προεπεξεργασία δεδομένων γυμναστηρίου (ερώτημα 3).

Είσοδος  : members_all.csv, members_synthetic_details.csv, visits.csv, occupancy_hourly.csv
           (τα παράγει το generate_gym_data.py)
Έξοδος   : features_churn.csv      -> ένας πίνακας μελών έτοιμος για πρόβλεψη churn
           features_occupancy.csv  -> ένας πίνακας ωρών έτοιμος για πρόβλεψη πληρότητας

Τα βήματα: έλεγχος ποιότητας -> καθαρισμός -> εξαγωγή χαρακτηριστικών με χρονική τομή
(ώστε να μη διαρρέει η απάντηση στο μοντέλο) -> διαχωρισμός train/test.
Η κλιμάκωση (scaling) ΔΕΝ γίνεται εδώ: θα γίνει στο ερώτημα 4 με fit μόνο στο train set.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ----------------------------- ΠΑΡΑΜΕΤΡΟΙ ------------------------------
SEED = 42
DIR = "."
START = pd.Timestamp("2025-01-01")
END = pd.Timestamp("2025-12-31")
CUTOFF = pd.Timestamp("2025-11-01")   # χρονική τομή: τα χαρακτηριστικά χρησιμοποιούν δεδομένα ΠΡΙΝ από αυτήν
MIN_VALID_MIN = 10                    # επίσκεψη < 10 λεπτά θεωρείται ύποπτη (π.χ. κλείσιμο, λάθος σάρωση)
TEST_DAYS = 28                        # πληρότητα: τελευταίες 28 ημέρες = test

members = pd.read_csv(f"{DIR}/members_all.csv")
details = pd.read_csv(f"{DIR}/members_synthetic_details.csv", parse_dates=["join_date", "leave_date"])
visits = pd.read_csv(f"{DIR}/visits.csv", parse_dates=["check_in", "check_out"])
occ = pd.read_csv(f"{DIR}/occupancy_hourly.csv", parse_dates=["timestamp"])

# =======================================================================
# 1. ΕΛΕΓΧΟΣ ΠΟΙΟΤΗΤΑΣ
# =======================================================================
print("=== 1. ΕΛΕΓΧΟΣ ΠΟΙΟΤΗΤΑΣ ===")
print(f"Μέλη: {len(members)} | Επισκέψεις: {len(visits)} | Ώρες πληρότητας: {len(occ)}")
print(f"Διπλότυπα μέλη: {members['member_id'].duplicated().sum()} | διπλότυπες επισκέψεις: {visits.duplicated().sum()}")
print(f"Επισκέψεις με άγνωστο μέλος: {(~visits['member_id'].isin(members['member_id'])).sum()}")
print(f"Κενά check_out: {visits['check_out'].isna().sum()} ({visits['check_out'].isna().mean():.1%}) | "
      f"κενές ηλικίες: {members['age'].isna().sum()}")
dur_raw = (visits["check_out"] - visits["check_in"]).dt.total_seconds() / 60
print(f"check_out <= check_in: {(dur_raw <= 0).sum()} | "
      f"επισκέψεις < {MIN_VALID_MIN} λεπτά: {(dur_raw < MIN_VALID_MIN).sum()} ({(dur_raw < MIN_VALID_MIN).mean():.2%})")
print(f"Ηλικία: {members['age'].min():.0f}-{members['age'].max():.0f} | "
      f"φύλο: {members['gender'].value_counts().to_dict()}")
c = members["avg_additional_charges_total"]
q1, q3 = c.quantile([0.25, 0.75])
n_out = int((c > q3 + 1.5 * (q3 - q1)).sum())
print(f"Πρόσθετες χρεώσεις: διάμεσος {c.median():.1f}, μέγιστο {c.max():.1f}, "
      f"ακραίες τιμές (κανόνας IQR) {n_out} | churn συνολικά: {members['churn'].mean():.1%}")

# =======================================================================
# 2. ΚΑΘΑΡΙΣΜΟΣ
# =======================================================================
# 2α. Κενό check_out: συμπληρώνεται με τη ΔΙΑΜΕΣΟ διάρκεια των έγκυρων επισκέψεων ΤΟΥ ΙΔΙΟΥ
#     μέλους (η διάρκεια εξαρτάται από τον τύπο πελάτη: 45' για μεσημεριανούς, 75' για
#     απογευματινούς, άρα ο γενικός μέσος θα έσβηνε αυτή τη διαφορά). Αν το μέλος δεν έχει
#     άλλη έγκυρη επίσκεψη, χρησιμοποιείται η γενική διάμεσος. Κρατάμε σημαία checkout_imputed.
visits["duration_min"] = dur_raw
visits["checkout_imputed"] = visits["check_out"].isna()
visits["short_visit"] = visits["duration_min"] < MIN_VALID_MIN
valid = visits["duration_min"].where(~visits["short_visit"])          # NaN για κενά και ύποπτα
member_med = valid.groupby(visits["member_id"]).transform("median")
fill = member_med.fillna(valid.median())
visits.loc[visits["checkout_imputed"], "duration_min"] = fill[visits["checkout_imputed"]]
visits.loc[visits["checkout_imputed"], "check_out"] = (
    visits.loc[visits["checkout_imputed"], "check_in"]
    + pd.to_timedelta(visits.loc[visits["checkout_imputed"], "duration_min"].round(), unit="m"))
# Οι ύποπτες επισκέψεις μετράνε ως επισκέψεις (συχνότητα) αλλά ΟΧΙ στη μέση διάρκεια.
visits["duration_valid"] = visits["duration_min"].where(~visits["short_visit"])

# 2β. Κενή ηλικία: διάμεσος ανά διάρκεια συμβολαίου (όχι ανά churn, γιατί θα διέρρεε το label).
members["age_imputed"] = members["age"].isna()
members["age"] = members["age"].fillna(members.groupby("contract_period")["age"].transform("median"))

# 2γ. Ακραίες τιμές χρεώσεων: ΔΕΝ διαγράφονται. Είναι πραγματικές τιμές (λίγο ασύμμετρη κατανομή)
#     και τα δέντρα απόφασης δεν επηρεάζονται. Για K-Means θα εφαρμοστεί κλιμάκωση.

print("\n=== 2. ΜΕΤΑ ΤΟΝ ΚΑΘΑΡΙΣΜΟ ===")
print(f"Κενά check_out: {visits['check_out'].isna().sum()} | κενές ηλικίες: {members['age'].isna().sum()} | "
      f"συμπληρωμένα check_out: {visits['checkout_imputed'].sum()}")

# =======================================================================
# 3. ΧΑΡΑΚΤΗΡΙΣΤΙΚΑ ΓΙΑ ΠΡΟΒΛΕΨΗ CHURN (με χρονική τομή)
# =======================================================================
# Για να μην διαρρεύσει η απάντηση: στο τέλος του έτους οι churners έχουν ΑΠΟΔΕΙΚΤΙΚΑ
# days_since_last >= 30 (αυτός είναι ο ορισμός του churn). Γι' αυτό υπολογίζω τα
# χαρακτηριστικά όπως ήταν στην ημερομηνία CUTOFF και ρωτάω "ποιος από τους ενεργούς
# εκείνη τη μέρα θα έχει φύγει μέχρι το END;". Έτσι το μοντέλο προβλέπει το μέλλον.
vb = visits[visits["check_in"] < CUTOFF]
g = vb.groupby("member_id")
join = details.set_index("member_id")["join_date"]


def window(lo, hi):
    """Επισκέψεις ανά μέλος στο διάστημα [lo, hi) και ημέρες που το μέλος ήταν ήδη εγγεγραμμένο."""
    cnt = vb[(vb["check_in"] >= lo) & (vb["check_in"] < hi)].groupby("member_id").size()
    cnt = cnt.reindex(join.index).fillna(0)
    exposed = (hi - join.clip(lower=lo)).dt.days.clip(lower=0)
    return cnt, exposed


w1, w0 = CUTOFF - pd.Timedelta(days=30), CUTOFF - pd.Timedelta(days=60)
c1, e1 = window(w1, CUTOFF)
c0, e0 = window(w0, w1)

F = pd.DataFrame(index=join.index)
F["days_since_last_visit"] = (CUTOFF - g["check_in"].max().dt.normalize()).reindex(F.index).dt.days
# Συχνότητα ανά εβδομάδα, διαιρεμένη με τις ημέρες που το μέλος υπήρχε ΗΔΗ στο παράθυρο.
# (Ο απλός λόγος visits_30d/visits_prev30d ήταν παραπλανητικός: τα νέα μέλη έχουν λίγο
# ιστορικό και φαίνονται "ανερχόμενα". Η κανονικοποίηση ανά ημέρες ένταξης το διορθώνει.)
F["visits_per_week_30d"] = c1 / (e1.clip(lower=1) / 7)
F["visits_per_week_prev30d"] = c0 / (e0.clip(lower=1) / 7)
F["trend_per_week"] = np.where(e0 >= 30, F["visits_per_week_30d"] - F["visits_per_week_prev30d"], 0.0)
span_weeks = ((CUTOFF - join.clip(lower=START)).dt.days.clip(lower=1) / 7)
F["visits_per_week_overall"] = g.size().reindex(F.index) / span_weeks
F["tenure_days"] = (CUTOFF - join).dt.days
F["avg_duration_min"] = g["duration_valid"].mean().reindex(F.index)
F["share_evening"] = vb.assign(e=vb["check_in"].dt.hour >= 17).groupby("member_id")["e"].mean().reindex(F.index)
F["share_weekend"] = vb.assign(w=vb["check_in"].dt.dayofweek >= 5).groupby("member_id")["w"].mean().reindex(F.index)
F["hour_std"] = vb.assign(h=vb["check_in"].dt.hour).groupby("member_id")["h"].std().reindex(F.index)
F["hour_std"] = F["hour_std"].fillna(0)        # μία μόνο επίσκεψη => καμία διακύμανση

# Στατικά χαρακτηριστικά. ΔΕΝ μπαίνουν: lifetime_months (για όσους έφυγαν μετριέται μέχρι την
# αποχώρηση), leave_date, true_profile (αποκαλύπτουν την απάντηση), join_date (το tenure το αντικαθιστά).
static = members.set_index("member_id")[["source", "age", "contract_period", "near_location",
                                         "promo_friends", "avg_additional_charges_total", "gender", "churn"]]
F = F.join(static)
F = pd.get_dummies(F, columns=["gender"], prefix="gender", dtype=int)   # one-hot: καμία σειρά M<F<Other

# Πληθυσμός: μέλη που ήταν ΕΝΕΡΓΑ στην τομή (είχαν έρθει τις τελευταίες 30 ημέρες).
# Όσοι είχαν ήδη φύγει νωρίτερα, ή δεν είχαν ακόμα εγγραφεί, δεν έχουν νόημα για πρόβλεψη.
active = F[F["days_since_last_visit"] <= 29].copy()
active = active.reset_index().rename(columns={"index": "member_id"})

active["split"] = "train"
_, test_idx = train_test_split(active.index, test_size=0.2, random_state=SEED, stratify=active["churn"])
active.loc[test_idx, "split"] = "test"
active.to_csv(f"{DIR}/features_churn.csv", index=False)

print("\n=== 3. ΠΙΝΑΚΑΣ CHURN (τομή", CUTOFF.date(), ") ===")
print(f"Μέλη στον πίνακα: {len(active)} από {len(members)} | εκτός: {len(members) - len(active)} (ήδη έφυγαν ή δεν είχαν ξεκινήσει)")
print(f"Churn στον πληθυσμό: {active['churn'].mean():.1%} (αναλογία περίπου 1:{(1 - active['churn'].mean()) / active['churn'].mean():.1f})")
print(active.groupby("source")["churn"].agg(["count", "mean"]).round(3).to_string())
print("Train/test:", active["split"].value_counts().to_dict(),
      "| churn train/test: %.3f / %.3f" % (active[active.split == "train"].churn.mean(),
                                          active[active.split == "test"].churn.mean()))
num = ["visits_per_week_30d", "days_since_last_visit", "visits_per_week_overall", "trend_per_week", "tenure_days"]
print("\nΜέση τιμή ανά κατηγορία (0 = έμεινε, 1 = έφυγε):")
print(active.groupby("churn")[num + ["avg_duration_min"]].mean().round(2).to_string())
print("\nΣυσχέτιση με churn:")
print(active[num + ["avg_duration_min", "share_evening", "hour_std", "age", "contract_period"]
             + ["churn"]].corr()["churn"].drop("churn").round(2).sort_values().to_string())

# =======================================================================
# 4. ΧΑΡΑΚΤΗΡΙΣΤΙΚΑ ΓΙΑ ΠΡΟΒΛΕΨΗ ΠΛΗΡΟΤΗΤΑΣ
# =======================================================================
# Στόχος: occupancy_pct (ποσοστό των ενεργών μελών που ήταν μέσα). ΔΕΝ μπαίνουν ως χαρακτηριστικά
# τα occupancy και active_members, γιατί το ποσοστό προκύπτει ακριβώς από αυτά.
occ = occ.sort_values(["date", "hour"]).reset_index(drop=True)
occ["date"] = pd.to_datetime(occ["date"])
occ["is_weekend"] = (occ["weekday"] >= 5).astype(int)
# Κυκλική κωδικοποίηση: ο Δεκέμβριος είναι "δίπλα" στον Ιανουάριο και η Κυριακή στη Δευτέρα.
occ["weekday_sin"], occ["weekday_cos"] = np.sin(2 * np.pi * occ["weekday"] / 7), np.cos(2 * np.pi * occ["weekday"] / 7)
occ["month_sin"], occ["month_cos"] = np.sin(2 * np.pi * occ["month"] / 12), np.cos(2 * np.pi * occ["month"] / 12)
# Υστερήσεις (lags): η ίδια ώρα χθες και πριν από 7 ημέρες, γνωστές τη στιγμή της πρόβλεψης.
by_hour = occ.groupby("hour")["occupancy_pct"]
occ["lag_1d"], occ["lag_7d"] = by_hour.shift(1), by_hour.shift(7)
occ = occ.dropna(subset=["lag_7d"]).copy()          # οι πρώτες 7 ημέρες δεν έχουν lag_7d
# Χρονικός διαχωρισμός: τα τελευταία 28 ημέρες είναι test (όχι τυχαίος, για να μη "βλέπει" το μέλλον).
cut = END - pd.Timedelta(days=TEST_DAYS - 1)
occ["split"] = np.where(occ["date"] >= cut, "test", "train")
cols = ["date", "hour", "weekday", "month", "is_weekend", "weekday_sin", "weekday_cos",
        "month_sin", "month_cos", "lag_1d", "lag_7d", "active_members", "occupancy", "occupancy_pct", "split"]
occ[cols].to_csv(f"{DIR}/features_occupancy.csv", index=False)

print("\n=== 4. ΠΙΝΑΚΑΣ ΠΛΗΡΟΤΗΤΑΣ ===")
print(f"Γραμμές: {len(occ)} | train: {(occ.split == 'train').sum()} | test: {(occ.split == 'test').sum()} "
      f"(από {cut.date()})")
