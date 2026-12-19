"""
Δεδομένα ανεξάρτητου γυμναστηρίου (project Εξόρυξης Δεδομένων).

Ενώνει ΠΡΑΓΜΑΤΙΚΑ δεδομένα μελών (Kaggle: gym_churn_us.csv) με ΣΥΝΘΕΤΙΚΑ check-in/check-out.
Ό,τι αφορά τις επισκέψεις (ημερομηνίες, ώρες, check-in, check-out) είναι ΣΥΝΘΕΤΙΚΟ για όλα
τα μέλη. Για τα μέλη του Kaggle παράγεται έτσι ώστε να συμφωνεί με τα πραγματικά τους
στοιχεία (διάρκεια παραμονής `lifetime_months`, `churn`, συμβόλαιο).

Παράγει 4 αρχεία CSV:
  members_all.csv                -> ΕΝΙΑΙΟΣ πίνακας μελών, στήλη `source` = kaggle | synthetic
  members_synthetic_details.csv  -> για ΟΛΑ τα μέλη: join_date, leave_date, true_profile (παραγόμενα)
  visits.csv                     -> ένα row ανά επίσκεψη (check_in, check_out), συνθετικό
  occupancy_hourly.csv           -> πληρότητα ανά ώρα + πόσα ενεργά μέλη υπήρχαν εκείνη τη μέρα

Βάλτε το gym_churn_us.csv στον ίδιο φάκελο (ή ορίστε τη μεταβλητή περιβάλλοντος KAGGLE_PATH).
Αν δεν βρεθεί, παράγονται μόνο πλήρως συνθετικά μέλη.

Ιδέα: ΔΕΝ γράφουμε "χειροκίνητα" ότι το απόγευμα έχει κίνηση. Ορίζουμε προφίλ πελατών
(πρωινός, απογευματινός, κ.λπ.) και η κίνηση ανά ώρα προκύπτει από το μείγμα των προφίλ.
"""
import os
import numpy as np
import pandas as pd

# ----------------------------- ΠΑΡΑΜΕΤΡΟΙ ------------------------------
SEED = 42                # ίδιο seed => ίδια δεδομένα σε κάθε εκτέλεση (αναπαραγωγιμότητα)
N_SYNTHETIC = 1000       # ΕΠΙΠΛΕΟΝ πλήρως συνθετικά μέλη (0 = μόνο τα μέλη του Kaggle)
START = pd.Timestamp("2025-01-01")
END = pd.Timestamp("2025-12-31")
OPEN_HOUR, CLOSE_HOUR = 6, 23     # ωράριο 06:00-23:00
LAPSE_DAYS = 30          # churn = καμία επίσκεψη για 30 ημέρες
DIRTY = True             # True: προσθέτει "βρώμικα" δεδομένα για το ερώτημα 3 (προεπεξεργασία)
OUT_DIR = "."
KAGGLE_PATH = os.environ.get("KAGGLE_PATH", "gym_churn_us.csv")

# Εποχικότητα: πολλαπλασιαστής ζήτησης ανά μήνα (Ιανουάριος/Σεπτέμβριος πάνω, Ιούλιος/Αύγουστος κάτω)
SEASON = {1: 1.30, 2: 1.10, 3: 1.00, 4: 1.00, 5: 0.95, 6: 0.90,
          7: 0.70, 8: 0.65, 9: 1.25, 10: 1.05, 11: 1.00, 12: 0.85}

# Προφίλ πελατών.
#  share           : ποσοστό των μελών
#  peak, spread    : ώρα αιχμής και πόσο "απλωμένη" είναι γύρω της (κανονική κατανομή)
#  visits_per_week : μέσος αριθμός επισκέψεων την εβδομάδα
#  duration        : (μέσος, τυπική απόκλιση) παραμονής σε λεπτά
#  weekend         : πολλαπλασιαστής για Σαββατοκύριακο
#  churn           : βασική πιθανότητα αποχώρησης
PROFILES = {
    "morning_regular": dict(share=0.15, peak=8,  spread=1.2, visits_per_week=4.5,
                            duration=(60, 12), weekend=0.6, churn=0.10),
    "evening_worker":  dict(share=0.50, peak=19, spread=1.8, visits_per_week=3.5,
                            duration=(75, 15), weekend=0.6, churn=0.18),
    "lunch_visitor":   dict(share=0.15, peak=13, spread=1.0, visits_per_week=2.5,
                            duration=(45, 10), weekend=0.2, churn=0.20),
    "casual":          dict(share=0.20, peak=17, spread=5.0, visits_per_week=1.5,
                            duration=(55, 15), weekend=1.2, churn=0.45),
}

# Τύπος συμβολαίου: (πιθανότητα, πολλαπλασιαστής churn).
# Τα μηνιαία συμβόλαια φεύγουν πιο εύκολα, τα ετήσια λιγότερο.
CONTRACTS = {"monthly": (0.55, 1.4), "6_months": (0.23, 1.0), "12_months": (0.22, 0.6)}
CONTRACT_MONTHS = {"monthly": 1, "6_months": 6, "12_months": 12}
CHURN_FACTOR = {CONTRACT_MONTHS[k]: v[1] for k, v in CONTRACTS.items()}

COLS = ["member_id", "source", "gender", "age", "contract_period", "near_location",
        "promo_friends", "avg_additional_charges_total", "lifetime_months", "churn"]
BORROWED = ["age", "near_location", "promo_friends", "avg_additional_charges_total"]

rng = np.random.default_rng(SEED)
HOURS = np.arange(OPEN_HOUR, CLOSE_HOUR)
NAMES = list(PROFILES)
SHARES = np.array([PROFILES[n]["share"] for n in NAMES])
BASE_CHURN = np.array([PROFILES[n]["churn"] for n in NAMES])


def hour_weights(peak, spread):
    """Βάρη ανά ώρα: καμπάνα γύρω από την ώρα αιχμής + μικρό 'πάτωμα',
    ώστε καμία ώρα του ωραρίου να μην έχει μηδενική πιθανότητα."""
    w = np.exp(-0.5 * ((HOURS - peak) / spread) ** 2) + 0.02
    return w / w.sum()


HW = {n: hour_weights(PROFILES[n]["peak"], PROFILES[n]["spread"]) for n in NAMES}


def load_kaggle(path):
    """Φορτώνει το πραγματικό dataset και κρατά μόνο τις στήλες που μας ενδιαφέρουν.
    Αφαιρούνται: Partner, Group_visits, Avg_class_frequency_* (δεν τις θέλουμε ΟΥΤΕ ως
    κρυφή είσοδο), Phone (καμία πληροφορία για το churn) και Month_to_end_contract
    (περιττή, συσχέτιση 0,97 με Contract_period)."""
    if not os.path.exists(path):
        print(f"[!] Δεν βρέθηκε το {path}. Συνεχίζω μόνο με συνθετικά μέλη.")
        return None
    k = pd.read_csv(path).rename(columns={
        "Near_Location": "near_location", "Promo_friends": "promo_friends",
        "Contract_period": "contract_period", "Age": "age",
        "Avg_additional_charges_total": "avg_additional_charges_total",
        "Lifetime": "lifetime_months", "Churn": "churn"})
    # ΠΑΡΑΔΟΧΗ: το αρχείο έχει gender 0/1 χωρίς λεξικό δεδομένων. Αντιστοιχίζουμε 1->M, 0->F.
    # Το φύλο δεν σχετίζεται με το churn (26,5% vs 26,6%), άρα η επιλογή δεν επηρεάζει τα αποτελέσματα.
    k["gender"] = k["gender"].map({1: "M", 0: "F"})
    k["member_id"] = [f"KGL-{i:04d}" for i in range(1, len(k) + 1)]
    k["source"] = "kaggle"
    k["avg_additional_charges_total"] = k["avg_additional_charges_total"].round(2)
    return k[COLS]


def profiles_given_churn(churn, months):
    """Διαλέγει προφίλ για κάθε ΠΡΑΓΜΑΤΙΚΟ μέλος του Kaggle ώστε να συμβαδίζει με το
    πραγματικό του churn (κανόνας Bayes): τα προφίλ με μεγαλύτερη πιθανότητα αποχώρησης
    (π.χ. 'casual') εμφανίζονται περισσότερο ανάμεσα σε όσους όντως έφυγαν. Χωρίς αυτό,
    το προφίλ θα ήταν ανεξάρτητο από το πραγματικό churn."""
    out = []
    for ch, cp in zip(churn, months):
        pc = np.clip(BASE_CHURN * CHURN_FACTOR[int(cp)], 0, 0.95)
        w = SHARES * (pc if ch == 1 else 1 - pc)
        out.append(rng.choice(NAMES, p=w / w.sum()))
    return np.array(out)


def simulate_member(prof_name, join, last_day, decays, need_recent):
    """Παράγει check-in/check-out για ένα μέλος. Επιστρέφει δύο πίνακες datetime64."""
    prof = PROFILES[prof_name]
    days = pd.date_range(max(join, START), last_day)

    # Πιθανότητα να έρθει κάθε μέρα = (επισκέψεις/εβδομάδα)/7 * εποχή * Σαββατοκύριακο
    season = np.array([SEASON[m] for m in days.month])
    weekend = np.where(days.dayofweek >= 5, prof["weekend"], 1.0)
    p = prof["visits_per_week"] / 7 * season * weekend

    # Όποιος θα φύγει, αραιώνει τις επισκέψεις του τις τελευταίες 28 ημέρες.
    # Αυτό είναι το μοτίβο που θα προσπαθήσει να "πιάσει" το μοντέλο churn.
    if decays:
        days_to_leave = np.asarray((last_day - days).days)
        p = p * np.where(days_to_leave < 28, 0.25 + 0.75 * days_to_leave / 28, 1.0)

    came = rng.random(len(days)) < np.clip(p, 0, 0.95)

    # Μέλη του Kaggle με churn=0 πρέπει να έχουν έρθει μέσα στις τελευταίες 30 ημέρες,
    # αλλιώς ο κανόνας των 30 ημερών θα τα χαρακτήριζε churn, αντίθετα με την πραγματική τιμή.
    if need_recent:
        recent = np.flatnonzero(np.asarray(days >= END - pd.Timedelta(days=LAPSE_DAYS - 1)))
        if not came[recent].any():
            came[rng.choice(recent)] = True
    if not came.any():                       # κάθε μέλος έχει τουλάχιστον μία επίσκεψη
        came[0] = True

    vdays = days[came]
    n = len(vdays)
    hours = rng.choice(HOURS, n, p=HW[prof_name])
    minutes = rng.integers(0, 60, n)
    check_in = (vdays.values + hours.astype("timedelta64[h]") + minutes.astype("timedelta64[m]"))
    duration = np.clip(rng.normal(*prof["duration"], n), 20, 180).round().astype(int)
    check_out = check_in + duration.astype("timedelta64[m]")
    check_out = np.minimum(check_out, vdays.values + np.timedelta64(CLOSE_HOUR, "h"))  # κλείνει στις 23:00
    return check_in, check_out


# ----------------------------- ΜΕΛΗ KAGGLE (πραγματικά στοιχεία) --------
kaggle = load_kaggle(KAGGLE_PATH)
parts = []
if kaggle is not None:
    n_k = len(kaggle)
    churn_k = kaggle["churn"].to_numpy()
    prof_k = profiles_given_churn(churn_k, kaggle["contract_period"].to_numpy())

    # Χρονοδιάγραμμα που συμφωνεί με τα πραγματικά `lifetime_months` και `churn`:
    #  - όσοι έφυγαν (churn=1): η τελευταία τους επίσκεψη είναι 30-59 ημέρες πριν το END,
    #    δηλαδή η αποχώρησή τους "επιβεβαιώνεται" μέσα στον τελευταίο μήνα (το Kaggle είναι
    #    στιγμιότυπο ενός μήνα: αυτοί έφυγαν τον τρέχοντα μήνα).
    #  - οι υπόλοιποι είναι ενεργοί μέχρι το END.
    #  - η εγγραφή τοποθετείται `lifetime_months` (+ τυχαίο κλάσμα μήνα) πριν.
    back_days = np.floor((kaggle["lifetime_months"].to_numpy() + rng.random(n_k)) * 30.44).astype(int)
    quit_offset = np.where(churn_k == 1, LAPSE_DAYS + rng.integers(0, 30, n_k), 0)
    last_day_k = END - pd.to_timedelta(quit_offset, unit="D")
    join_k = last_day_k - pd.to_timedelta(back_days, unit="D")
    parts.append(pd.DataFrame({
        "member_id": kaggle["member_id"].to_numpy(), "source": "kaggle", "profile": prof_k,
        "join_date": join_k.to_numpy(), "last_day": last_day_k.to_numpy(),
        "decays": churn_k == 1, "need_recent": churn_k == 0}))

# ----------------------------- ΠΛΗΡΩΣ ΣΥΝΘΕΤΙΚΑ ΜΕΛΗ -------------------
if N_SYNTHETIC > 0 or kaggle is None:
    n_s = N_SYNTHETIC if N_SYNTHETIC > 0 else 1000
    prof_s = rng.choice(NAMES, n_s, p=SHARES)
    contracts_s = rng.choice(list(CONTRACTS), n_s, p=[v[0] for v in CONTRACTS.values()])
    # Φύλο: M, F ή Other (άλλο / δεν επιθυμώ να απαντήσω), όπως σε μια φόρμα εγγραφής
    gender_s = rng.choice(["M", "F", "Other"], n_s, p=[0.485, 0.485, 0.03])

    # Εγγραφές στους πρώτους ~9 μήνες, ώστε να υπάρχει χρόνος να "φύγουν" μέχρι το END
    join_s = START + pd.to_timedelta(rng.integers(0, 270, n_s), unit="D")
    p_churn = np.clip([PROFILES[p]["churn"] * CONTRACTS[c][1]
                       for p, c in zip(prof_s, contracts_s)], 0, 0.95)
    will_quit = rng.random(n_s) < p_churn
    quit_dates = join_s + pd.to_timedelta(rng.integers(45, 300, n_s), unit="D")
    will_quit = will_quit & np.asarray(quit_dates <= END)
    last_day_s = pd.DatetimeIndex(np.where(will_quit, quit_dates.to_numpy(), np.datetime64(END)))
    parts.append(pd.DataFrame({
        "member_id": [f"SYN-{i:04d}" for i in range(1, n_s + 1)], "source": "synthetic",
        "profile": prof_s, "join_date": join_s.to_numpy(), "last_day": last_day_s.to_numpy(),
        "decays": will_quit, "need_recent": False}))

roster = pd.concat(parts, ignore_index=True)
is_k = (roster["source"] == "kaggle").to_numpy()

# ----------------------------- ΕΠΙΣΚΕΨΕΙΣ ------------------------------
visit_parts = []
for r in roster.itertuples(index=False):
    ci, co = simulate_member(r.profile, pd.Timestamp(r.join_date), pd.Timestamp(r.last_day),
                             r.decays, r.need_recent)
    visit_parts.append(pd.DataFrame({"member_id": r.member_id, "check_in": ci, "check_out": co}))
visits = pd.concat(visit_parts).sort_values("check_in").reset_index(drop=True)

# ----------------------------- ΟΡΙΣΜΟΣ CHURN ---------------------------
# leave_date = ημέρα τελευταίας επίσκεψης + 30 ημέρες. churn = 1 μόνο αν αυτή η ημερομηνία
# έχει ήδη περάσει μέχρι το END (όσοι ήρθαν τις τελευταίες 30 ημέρες θεωρούνται ενεργοί).
# Άρα churn=1 <=> υπάρχει leave_date.
last_visit = visits.groupby("member_id")["check_in"].max().dt.normalize().reindex(roster["member_id"])
leave_dates = last_visit + pd.Timedelta(days=LAPSE_DAYS)
churn = (leave_dates <= END).to_numpy()

if kaggle is not None:   # έλεγχος: τα συνθετικά check-in δεν πρέπει να αλλάζουν το πραγματικό churn
    mismatch = int((churn[is_k] != kaggle["churn"].to_numpy().astype(bool)).sum())
    print(f"Έλεγχος: μέλη Kaggle όπου το churn από τις επισκέψεις διαφέρει από το πραγματικό = {mismatch}")

# ----------------------------- ΠΛΗΡΟΤΗΤΑ ΑΝΑ ΩΡΑ -----------------------
# Για κάθε επίσκεψη μετράμε σε ποιες ώρες ήταν μέσα το μέλος.
t0 = START.to_datetime64()
h_in = ((visits["check_in"].values - t0) // np.timedelta64(1, "h")).astype(int)
h_out = (((visits["check_out"].values - t0) - np.timedelta64(1, "m"))
         // np.timedelta64(1, "h")).astype(int)
n_days = (END - START).days + 1
n_hours = n_days * 24
counts = np.zeros(n_hours, dtype=int)
for k in range(5):                       # μια επίσκεψη (max 3 ώρες) καλύπτει το πολύ 4 ωριαία διαστήματα
    idx = h_in + k
    mask = idx <= h_out
    np.add.at(counts, idx[mask], 1)

# Ενεργά μέλη ανά ημέρα: από την εγγραφή μέχρι το leave_date (ή το END αν δεν έφυγαν).
# Τα μέλη του Kaggle είναι "επιζώντες" (όσοι έφυγαν παλιότερα δεν υπάρχουν στο αρχείο), άρα
# ο αριθμός μελών αυξάνεται μέσα στο έτος. Γι' αυτό υπολογίζουμε και το ποσοστό πληρότητας
# ως προς τα ενεργά μέλη (occupancy_pct), που δεν επηρεάζεται από αυτή την αύξηση.
s_i = (pd.Series(roster["join_date"]).clip(lower=START) - START).dt.days.to_numpy()
e_i = (leave_dates.where(churn, END).clip(upper=END) - START).dt.days.to_numpy()
diff = np.zeros(n_days + 1, dtype=int)
np.add.at(diff, s_i, 1)
np.add.at(diff, e_i + 1, -1)
active_per_day = np.cumsum(diff)[:n_days]

ts = START + pd.to_timedelta(np.arange(n_hours), unit="h")
occupancy = pd.DataFrame({"timestamp": ts, "date": ts.date, "hour": ts.hour,
                          "weekday": ts.dayofweek, "month": ts.month,
                          "occupancy": counts,
                          "active_members": np.repeat(active_per_day, 24)})
occupancy["occupancy_pct"] = (100 * occupancy["occupancy"] / occupancy["active_members"]).round(2)
occupancy = occupancy[(occupancy["hour"] >= OPEN_HOUR) & (occupancy["hour"] < CLOSE_HOUR)]

# ----------------------------- ΠΙΝΑΚΑΣ ΜΕΛΩΝ ---------------------------
# Διάρκεια παραμονής (μήνες) για τα συνθετικά μέλη: από την εγγραφή μέχρι την τελευταία
# επίσκεψη (αν έφυγαν) ή το END (αν είναι ενεργά). Στα μέλη του Kaggle κρατάμε την πραγματική τιμή.
ref_date = last_visit.where(churn, END)
tenure = ((ref_date.to_numpy() - roster["join_date"].to_numpy())
          / np.timedelta64(1, "D") / 30.44).astype(int)

syn = None
if (~is_k).any():
    sm = ~is_k
    syn = pd.DataFrame({
        "member_id": roster.loc[sm, "member_id"].to_numpy(),
        "source": "synthetic",
        "gender": gender_s,
        "contract_period": [CONTRACT_MONTHS[c] for c in contracts_s],
        "lifetime_months": tenure[sm],
        "churn": churn[sm].astype(int),
    })
    # Τα χαρακτηριστικά που δεν παράγονται από τις επισκέψεις (ηλικία, κοντινή τοποθεσία,
    # προσφορά φίλου, πρόσθετες χρεώσεις) τα δανειζόμαστε από πραγματικά μέλη του Kaggle με
    # ΙΔΙΑ διάρκεια συμβολαίου και ΙΔΙΟ churn, ώστε να διατηρούνται οι πραγματικές σχέσεις.
    if kaggle is not None:
        pools = {key: g for key, g in kaggle.groupby(["contract_period", "churn"])}
        picked = []
        for cp, ch in zip(syn["contract_period"], syn["churn"]):
            pool = pools.get((cp, ch))
            if pool is None:                   # σπάνιος συνδυασμός: κρατάμε μόνο τη διάρκεια
                pool = kaggle[kaggle["contract_period"] == cp]
            picked.append(pool.iloc[rng.integers(len(pool))])
        picked = pd.DataFrame(picked).reset_index(drop=True)
        for col in BORROWED:
            syn[col] = picked[col].to_numpy()
    else:                                      # εφεδρική παραγωγή αν λείπει το Kaggle
        syn["age"] = np.clip(rng.normal(29, 4, len(syn)).round(), 18, 45).astype(int)
        syn["near_location"] = (rng.random(len(syn)) < 0.85).astype(int)
        syn["promo_friends"] = (rng.random(len(syn)) < 0.3).astype(int)
        syn["avg_additional_charges_total"] = rng.gamma(2.0, 73.0, len(syn)).round(2)
    syn = syn[COLS]

# Στοιχεία που παράγονται από το script. Τα κρατάμε σε ξεχωριστό αρχείο γιατί το leave_date
# και το true_profile αποκαλύπτουν την απάντηση (data leakage), άρα δεν μπαίνουν στο μοντέλο.
details = pd.DataFrame({
    "member_id": roster["member_id"].to_numpy(),
    "join_date": roster["join_date"].dt.date.to_numpy(),
    "leave_date": leave_dates.where(churn).dt.date.to_numpy(),
    "true_profile": roster["profile"].to_numpy(),
})

# ----------------------------- "ΒΡΩΜΙΚΑ" ΔΕΔΟΜΕΝΑ (προαιρετικά) ---------
# Στην πράξη τα δεδομένα δεν είναι καθαρά: κάποιοι ξεχνούν να περάσουν την κάρτα στην έξοδο
# και κάποια πεδία μένουν κενά. Η ηλικία αλλοιώνεται ΜΟΝΟ στα συνθετικά, όχι στα πραγματικά μέλη.
if DIRTY:
    visits.loc[rng.random(len(visits)) < 0.03, "check_out"] = pd.NaT
    if syn is not None:
        syn.loc[rng.random(len(syn)) < 0.02, "age"] = np.nan

frames = [f for f in (kaggle, syn) if f is not None]
members_all = pd.concat(frames, ignore_index=True)

# ----------------------------- ΑΠΟΘΗΚΕΥΣΗ -------------------------------
members_all.to_csv(f"{OUT_DIR}/members_all.csv", index=False)
details.to_csv(f"{OUT_DIR}/members_synthetic_details.csv", index=False)
visits.to_csv(f"{OUT_DIR}/visits.csv", index=False)
occupancy.to_csv(f"{OUT_DIR}/occupancy_hourly.csv", index=False)

# ----------------------------- ΣΥΝΟΨΗ -----------------------------------
print(f"Μέλη: {len(members_all)} | Επισκέψεις: {len(visits)}")
print("\nΜέλη και churn ανά πηγή:")
print(members_all.groupby("source")["churn"].agg(["count", "mean"]).round(3).to_string())
print("\nΕνεργά μέλη (μέσος όρος) και μέση πληρότητα % ανά μήνα:")
print(occupancy.groupby("month")[["active_members", "occupancy_pct"]].mean().round(1).to_string())
print("\nΜέση πληρότητα ανά ώρα (πλήθος ατόμων και % των ενεργών μελών):")
print(occupancy.groupby("hour")[["occupancy", "occupancy_pct"]].mean().round(1).to_string())
