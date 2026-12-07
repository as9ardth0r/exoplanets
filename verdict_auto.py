"""
Classement automatique des candidats qui n'ont pas encore de verdict.

Pour chaque étoile « a_verifier » absente de verdicts.csv, ce script :
  1. télécharge la courbe de lumière TESS et refait la recherche BLS ;
  2. applique les tests qu'on faisait à l'œil :
       - durée du creux trop longue pour un transit      -> variable
       - étoile qui ondule en dehors du creux            -> variable
       - éclipse secondaire à mi-période                 -> binaire
       - creux pairs et impairs de profondeurs différentes -> binaire
       - objet trop gros d'après la taille de l'étoile   -> binaire
       - creux en V sans fond plat                       -> marginal
       - un seul transit / signal trop faible            -> marginal
       - sinon                                           -> candidat
  3. enregistre le graphique (même mise en page que exoplanet_bls_generic.py)
     et ajoute une ligne à verdicts.csv, marquée « (auto) ».

Un verdict « (auto) » reste un tri : relis-le quand tu veux et remplace-le
à la main dans verdicts.csv, le script ne touche jamais une ligne existante.

Usage :
    python3 verdict_auto.py --verdicts ../exoplanets-site/verdicts.csv --raw-dir ../exoplanets-site/raw
    python3 verdict_auto.py --tic 427317404 --dry-run     (une étoile, sans rien écrire)
"""

import argparse
import csv
import glob
import logging
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
# Importer astroquery et lightkurve AVANT de toucher à leurs loggers :
# depuis astroquery 0.4.12, un logger "astroquery" créé avant l'import
# fait planter la bibliothèque ('Logger' object has no attribute '_set_defaults').
import astroquery  # noqa: E402,F401
import lightkurve  # noqa: E402,F401
logging.getLogger("lightkurve").setLevel(logging.ERROR)
logging.getLogger("astroquery").setLevel(logging.ERROR)

RJUP_PAR_RSOL = 9.73

COLONNES = ["tic_id", "stamp_class", "stamp_label", "periode", "snr", "note"]


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------

def telecharger(tic, max_sectors=10):
    import lightkurve as lk
    res = lk.search_lightcurve(f"TIC {tic}", author="SPOC", exptime=120)
    if len(res) == 0:
        return None, 0
    res = res[:max_sectors]
    lcs = res.download_all()
    lc = lcs.stitch().remove_nans()
    return lc, len(res)


def rayon_etoile(tic):
    try:
        from astroquery.mast import Catalogs
        r = Catalogs.query_criteria(catalog="Tic", ID=str(tic))
        if len(r) and r[0]["rad"] and np.isfinite(float(r[0]["rad"])):
            return float(r[0]["rad"])
    except Exception:
        pass
    return None


def nettoyer(lc, masque=None):
    """Aplanit la tendance longue en protégeant les transits, puis retire
    seulement les points aberrants vers le HAUT (les retirer vers le bas
    effacerait le fond des transits profonds)."""
    plat = None
    if masque is not None and np.mean(masque) < 0.4:
        try:
            plat = lc.flatten(window_length=901, mask=masque)
        except Exception:
            plat = None
    lc = plat if plat is not None else lc.flatten(window_length=901)
    return lc.remove_outliers(sigma_lower=float("inf"), sigma_upper=4)


def chercher(lc, pmin, pmax, n=10000):
    grille = np.linspace(pmin, pmax, n)
    bls = lc.to_periodogram(method="bls", period=grille, frequency_factor=500)
    return bls


# --------------------------------------------------------------------------
# Mesures
# --------------------------------------------------------------------------

def mesures(lc, periode, t0, duree):
    t = lc.time.value
    f = np.asarray(lc.flux.value, dtype=float)
    ok = np.isfinite(f)
    t, f = t[ok], f[ok]

    phase = ((t - t0) / periode + 0.5) % 1 - 0.5          # en fraction de période
    q = duree / periode                                     # durée en fraction de période
    cycle = np.round((t - t0) / periode).astype(int)

    dans = np.abs(phase) < 0.35 * q
    coeur = np.abs(phase) < 0.15 * q
    bord = (np.abs(phase) >= 0.35 * q) & (np.abs(phase) < 0.5 * q)
    hors = np.abs(phase) > 1.5 * q
    second = np.abs(np.abs(phase) - 0.5) < 0.35 * q

    m = {"q": q}
    if dans.sum() < 5 or hors.sum() < 50:
        m["valide"] = False
        return m
    m["valide"] = True

    niveau = np.median(f[hors])
    bruit = 1.4826 * np.median(np.abs(f[hors] - niveau))
    m["bruit"] = bruit

    def prof(sel):
        if sel.sum() < 3:
            return np.nan, np.inf
        return niveau - np.median(f[sel]), 1.2533 * bruit / np.sqrt(sel.sum())

    m["profondeur"], err = prof(dans)
    m["snr"] = m["profondeur"] / err if err > 0 else 0

    # Nombre de transits réellement couverts par les données
    m["n_transits"] = len(set(cycle[dans]))

    # Pairs / impairs
    pi, ei = prof(dans & (cycle % 2 == 1))
    pp, ep = prof(dans & (cycle % 2 == 0))
    m["pair_impair_sigma"] = abs(pi - pp) / np.hypot(ei, ep) if np.isfinite(pi) and np.isfinite(pp) else 0

    # Éclipse secondaire
    ps, es = prof(second)
    m["secondaire"] = ps if np.isfinite(ps) else 0
    m["secondaire_sigma"] = ps / es if np.isfinite(ps) and es > 0 else 0

    # Forme : fond plat (U) ou pointu (V). Profil moyen du creux, puis
    # rapport profondeur moyenne / profondeur maximale (U ~ 0.85, V ~ 0.5).
    bords = np.linspace(-1.5 * q, 1.5 * q, 31)
    profil = []
    for a, b in zip(bords[:-1], bords[1:]):
        s = (phase >= a) & (phase < b)
        profil.append(niveau - np.median(f[s]) if s.sum() >= 3 else np.nan)
    profil = np.array(profil)
    m["forme_v"] = False
    if np.isfinite(profil).sum() > 10 and np.nanmax(profil) > 0:
        fond = np.nanmax(profil)
        utiles = profil[np.isfinite(profil) & (profil > 0.15 * fond)]
        if len(utiles) >= 4:
            m["platitude"] = float(np.mean(utiles) / fond)
            m["forme_v"] = m["platitude"] < 0.62

    # Variabilité hors transit : dispersion des moyennes par tranches de phase
    tranches = np.linspace(-0.5, 0.5, 41)
    moyennes = []
    for a, b in zip(tranches[:-1], tranches[1:]):
        s = hors & (phase >= a) & (phase < b)
        if s.sum() > 10:
            moyennes.append(np.median(f[s]))
    m["ondulation"] = (np.max(moyennes) - np.min(moyennes)) if len(moyennes) > 5 else 0
    return m


def juger(m, rayon, n_secteurs):
    """Renvoie (classe, étiquette, phrases) à partir des mesures."""
    p = []
    d = m.get("profondeur", 0)
    if m["q"] > 0.15:
        return "reject", "Variable", [f"Le « creux » occupe {m['q']:.0%} de la période : bien trop long pour un transit, c'est une variation de l'étoile."]
    if m.get("valide") and m.get("ondulation", 0) > max(0.5 * max(d, 0), 6 * m["bruit"] / np.sqrt(40)):
        return "reject", "Variable", ["L'étoile ondule nettement sur tout le cycle : variabilité plutôt que transit."]
    if not m.get("valide") or not np.isfinite(d) or d <= 0:
        return "marginal", "Signal non retrouvé", ["Le creux n'apparaît plus clairement quand on refait l'analyse."]

    p.append(f"Creux de {d:.2%} ({m['n_transits']} transit(s) observé(s), {n_secteurs} secteur(s)).")

    rp = None
    if rayon:
        rp = np.sqrt(d) * rayon * RJUP_PAR_RSOL
        p.append(f"Étoile de {rayon:.2f} R☉ : objet d'environ {rp:.2f} R♃.")

    if m["secondaire_sigma"] > 5 and m["secondaire"] > 0.05 * d:
        return "reject", "Binaire", p + [f"Seconde éclipse visible à mi-période ({m['secondaire']:.2%}) : signature d'une binaire à éclipses."]
    if m["pair_impair_sigma"] > 4:
        return "reject", "Binaire", p + ["Les creux pairs et impairs n'ont pas la même profondeur : deux étoiles qui s'éclipsent à tour de rôle."]
    if rp and rp > 2.2:
        return "reject", "Binaire", p + ["Trop gros pour une planète : probablement une petite étoile en transit."]
    if m["n_transits"] < 2:
        return "marginal", "Transit unique", p + ["Un seul transit dans les données : la période n'est pas contrainte."]
    if m["snr"] < 7:
        return "marginal", "Signal faible", p + ["Signal trop faible pour conclure."]
    if m["forme_v"]:
        return "marginal", "Forme en V", p + ["Creux pointu sans fond plat : souvent une binaire rasante, à confirmer."]
    if rp and rp > 1.5:
        return "marginal", "À confirmer", p + ["Taille à la limite haute des planètes géantes : prudence."]
    return "candidat", "Candidat", p + ["Profil compatible avec une planète : fond plat, pas d'éclipse secondaire, creux réguliers."]


# --------------------------------------------------------------------------
# Graphique (même mise en page que exoplanet_bls_generic.py, pour le recadrage du site)
# --------------------------------------------------------------------------

def graphique(lc, bls, periode, t0, duree, tic, chemin):
    fig, axes = plt.subplots(3, 1, figsize=(9, 11))
    bls.plot(ax=axes[0])
    axes[0].set_title(f"Périodogramme BLS — TIC {tic}")
    lc.fold(period=periode, epoch_time=t0, normalize_phase=True).scatter(ax=axes[1])
    axes[1].set_title("Cycle complet (phase normalisée) — chercher une 2e éclipse à ±0.5")
    axes[1].set_xlabel("Phase (fraction de période)")
    lc.fold(period=periode, epoch_time=t0).scatter(ax=axes[2])
    demi = max(3 * duree, 0.03 * periode)
    axes[2].set_xlim(-demi, demi)
    axes[2].set_title(f"Zoom sur le transit — période = {periode:.4f} j")
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------

def analyser(tic, raw_dir, pmin=0.5, pmax=20, image_seule=False):
    lc_brute, n_secteurs = telecharger(tic)
    if lc_brute is None:
        return None
    # 1er passage pour trouver le transit, 2e passage en le protégeant pendant l'aplanissement
    lc = nettoyer(lc_brute)
    bls = chercher(lc, pmin, pmax)
    P = float(bls.period_at_max_power.value)
    t0 = float(bls.transit_time_at_max_power.value)
    dur = float(bls.duration_at_max_power.value)
    # on protège le transit ET l'endroit d'une éventuelle éclipse secondaire
    masque = (lc_brute.create_transit_mask(period=P, transit_time=t0, duration=1.5 * dur)
              | lc_brute.create_transit_mask(period=P, transit_time=t0 + P / 2, duration=1.5 * dur))
    lc = nettoyer(lc_brute, masque)
    bls = chercher(lc, pmin, pmax)
    P = float(bls.period_at_max_power.value)
    t0 = float(bls.transit_time_at_max_power.value)
    dur = float(bls.duration_at_max_power.value)

    if raw_dir:
        os.makedirs(raw_dir, exist_ok=True)
        graphique(lc, bls, P, t0, dur, tic, os.path.join(raw_dir, f"resultat_TIC_{tic}.png"))
    if image_seule:
        return {"tic_id": str(tic)}

    m = mesures(lc, P, t0, dur)
    classe, etiquette, phrases = juger(m, rayon_etoile(tic), n_secteurs)

    return {
        "tic_id": str(tic), "stamp_class": classe, "stamp_label": f"{etiquette} (auto)",
        "periode": f"{P:.4f}", "snr": f"{m.get('snr', 0):.1f}",
        "note": " ".join(phrases) + " Classement automatique, pas encore relu à l'œil.",
    }


def a_traiter(verdicts, pattern):
    import pandas as pd
    deja = set()
    if os.path.exists(verdicts):
        with open(verdicts, newline="", encoding="utf-8") as f:
            deja = {r["tic_id"] for r in csv.DictReader(f)}
    fichiers = glob.glob(pattern)
    if not fichiers:
        return []
    df = pd.concat([pd.read_csv(x) for x in fichiers])
    a = df[df["verdict_auto"] == "a_verifier"].copy()
    a["tic"] = a["nom"].str.replace("TIC ", "", regex=False)
    a = a[~a["tic"].isin(deja)].sort_values("snr_max", ascending=False).drop_duplicates("tic")
    return list(a["tic"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", default="verdicts.csv")
    ap.add_argument("--raw-dir", default="raw")
    ap.add_argument("--pattern", default="resultats_S*.csv")
    ap.add_argument("--tic", nargs="*", help="Étoiles précises (sinon : toutes celles sans verdict)")
    ap.add_argument("--max", type=int, default=40, help="Nombre maximum d'étoiles par lancement")
    ap.add_argument("--dry-run", action="store_true", help="Affiche les verdicts sans rien écrire")
    ap.add_argument("--images-manquantes", action="store_true",
                    help="Génère aussi le graphique des étoiles déjà classées qui n'ont pas d'image sur le site")
    args = ap.parse_args()

    if args.images_manquantes and os.path.exists(args.verdicts):
        site = os.path.dirname(os.path.abspath(args.verdicts))
        with open(args.verdicts, newline="", encoding="utf-8") as f:
            classees = [r["tic_id"] for r in csv.DictReader(f)]
        sans = [t for t in classees
                if not os.path.exists(os.path.join(site, "assets", "crop", f"tic-{t}.png"))
                and not os.path.exists(os.path.join(args.raw_dir, f"resultat_TIC_{t}.png"))][:args.max]
        print(f"{len(sans)} étoile(s) déjà classée(s) sans image")
        for tic in sans:
            print(f"  graphique de TIC {tic}...", flush=True)
            try:
                analyser(tic, args.raw_dir, image_seule=True)
            except Exception as e:
                print(f"   échec ({e}), on passe")

    liste = args.tic or a_traiter(args.verdicts, args.pattern)
    liste = liste[:args.max]
    print(f"{len(liste)} étoile(s) à classer automatiquement")
    if not liste:
        return

    nouveau = not os.path.exists(args.verdicts)
    champs = COLONNES
    if not nouveau:
        with open(args.verdicts, newline="", encoding="utf-8") as f:
            champs = next(csv.reader(f), COLONNES) or COLONNES
    for i, tic in enumerate(liste, 1):
        print(f"[{i}/{len(liste)}] TIC {tic}...", flush=True)
        try:
            v = analyser(tic, None if args.dry_run else args.raw_dir)
        except Exception as e:
            print(f"   échec ({e}), on passe")
            continue
        if v is None:
            print("   aucune donnée, on passe")
            continue
        print(f"   -> {v['stamp_label']} : {v['note']}")
        if not args.dry_run:
            with open(args.verdicts, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
                if nouveau:
                    w.writeheader(); nouveau = False
                w.writerow(v)


if __name__ == "__main__":
    main()
