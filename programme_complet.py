"""
programme_complet.py : le programme entier dans un seul fichier.

Regroupe les modules du groupe :
    - filtres.py                    : chargement et prétraitement des images
    - face_detection.py             : détection des visages par réseau DNN
    - privacy_filter.py             : floutage des visages détectés
    - main.py                       : assemblage et exécution

Pipeline : charger l'image -> détecter les visages -> flouter -> sauvegarder -> afficher.
Évaluation : comparer les détections aux annotations WIDER FACE -> matrice de
confusion + métriques (précision, rappel, F1, AP, IoU moyen).

Utilisation :
    python programme_complet.py chemin_image.jpg                (une image)
    python programme_complet.py dossier_images                  (toutes les images d'un dossier)
    python programme_complet.py dossier_images --sans-affichage (traitement par lot, sans fenêtres)
    python programme_complet.py image.jpg --seuil 0.3           (seuil de confiance différent)
    python programme_complet.py --evaluer                       (matrice de confusion + métriques
                                                                 sur tout WIDER_val)
    python programme_complet.py --evaluer --nombre 20           (test rapide sur 20 photos au hasard)
    python programme_complet.py dataset --evaluer               (évaluer un autre dossier annoté)

Dépendances : opencv-python (< 5, le format Caffe a été retiré d'OpenCV 5), numpy
"""
import argparse
import csv
import random
import time
import unicodedata
import urllib.request
from pathlib import Path

import cv2
import numpy as np


# =============================================================================
# CONFIGURATION
# =============================================================================
DOSSIER_SCRIPT = Path(__file__).resolve().parent

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DOSSIER_RESULTATS = DOSSIER_SCRIPT / "resultats"

# Jeu de validation WIDER FACE (3226 images, 61 catégories) et ses annotations
DOSSIER_WIDER = Path(r"C:\Games\Python\OpenCv\Wider Face")
DOSSIER_EVALUATION = DOSSIER_WIDER / "WIDER_val"
DOSSIER_ANNOTATIONS = DOSSIER_WIDER / "wider_face_split" / "wider_face_split"

PROTOTXT_PATH = DOSSIER_SCRIPT / "deploy.prototxt"
MODEL_PATH = DOSSIER_SCRIPT / "res10_300x300_ssd_iter_140000.caffemodel"
PROTOTXT_URL = ("https://raw.githubusercontent.com/opencv/opencv/master/"
                "samples/dnn/face_detector/deploy.prototxt")
MODEL_URL = ("https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
             "dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel")

TAILLE_ENTREE = (300, 300)                 # taille attendue par le réseau
MOYENNE_BGR = (104.0, 177.0, 123.0)        # moyenne soustraite à l'entraînement
SEUIL_CONFIANCE = 0.5
HAUTEUR_AFFICHAGE = 700

SEUIL_IOU = 0.5        # recouvrement minimal pour qu'une détection compte comme correcte
SEUIL_MIN_AP = 0.05    # seuil très bas : garde toutes les détections pour calculer l'AP
GRAINE = 0             # tirage aléatoire reproductible pour --nombre
MAX_BARRES = 10        # au-delà, le rapport montre les 5 meilleures et 5 moins bonnes catégories


# =============================================================================
# PARTIE 1 : CHARGEMENT ET PRÉTRAITEMENT
# =============================================================================
def load_img(path):
    """Charge une image en BGR. Retourne None si le fichier est introuvable ou illisible.

    np.fromfile + imdecode au lieu de cv2.imread : imread échoue sous Windows
    dès que le chemin contient des accents (ex. « Données/été.jpg »).
    """
    try:
        donnees = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(donnees, cv2.IMREAD_COLOR)


def save_img(path, image):
    """Enregistre une image (fonctionne aussi avec des chemins accentués)."""
    ok, tampon = cv2.imencode(Path(path).suffix, image)
    if ok:
        tampon.tofile(str(path))


def creat_blob(img):
    """Prépare l'image pour le réseau : 300x300, soustraction de la moyenne, format NCHW.

    cv2.dnn.blobFromImage fait exactement le même calcul que la version NumPy
    d'origine (resize, astype, soustraction, transpose, expand_dims), mais en
    une seule passe en C++.
    """
    return cv2.dnn.blobFromImage(img, 1.0, TAILLE_ENTREE, MOYENNE_BGR)


# =============================================================================
# PARTIE 2 : DÉTECTION DE VISAGES PAR IA
# =============================================================================
def initialiser_modele_dnn():
    """Télécharge (au premier lancement) et charge le modèle DNN en mémoire."""
    if not PROTOTXT_PATH.exists():
        print("[IA] Téléchargement de l'architecture du réseau...")
        urllib.request.urlretrieve(PROTOTXT_URL, str(PROTOTXT_PATH))
    if not MODEL_PATH.exists():
        print("[IA] Téléchargement des poids du modèle...")
        urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))

    return cv2.dnn.readNet(str(MODEL_PATH), str(PROTOTXT_PATH))


def detecter_visages_scores(image, net, seuil_confiance):
    """Retourne (boites, scores) : boites = tableau Nx4 (startX, startY, endX, endY)."""
    h, w = image.shape[:2]

    net.setInput(creat_blob(image))
    # Sortie du réseau : (1, 1, N, 7) -> [_, classe, confiance, x1, y1, x2, y2]
    detections = net.forward()[0, 0]

    # Filtrage vectorisé (NumPy) au lieu d'une boucle Python sur les 200 détections
    detections = detections[detections[:, 2] > seuil_confiance]
    boites = (detections[:, 3:7] * (w, h, w, h)).astype(int)

    # Garder les boîtes dans l'image, puis retirer celles qui sont vides
    boites[:, [0, 2]] = np.clip(boites[:, [0, 2]], 0, w)
    boites[:, [1, 3]] = np.clip(boites[:, [1, 3]], 0, h)
    valides = (boites[:, 2] > boites[:, 0]) & (boites[:, 3] > boites[:, 1])

    return boites[valides], detections[valides, 2]


def detecter_visages(image, net, seuil_confiance):
    """Reçoit l'image brute et retourne la liste des boîtes (startX, startY, endX, endY)."""
    boites, _ = detecter_visages_scores(image, net, seuil_confiance)
    return [tuple(b) for b in boites.tolist()]


# =============================================================================
# PARTIE 3 : FLOUTAGE DES VISAGES
# =============================================================================
def flouter_visages(image, coordonnees):
    """Retourne une copie de l'image où chaque région détectée est floutée.

    Le flou est proportionnel à la taille du visage (environ la moitié de son
    plus petit côté) : un grand visage reçoit un flou fort, un petit visage un
    flou adapté. L'ancienne limite fixe de 51 px laissait les grands visages
    reconnaissables.
    """
    image_floutee = image.copy()

    for (startX, startY, endX, endY) in coordonnees:
        visage = image_floutee[startY:endY, startX:endX]
        hauteur, largeur = visage.shape[:2]

        taille = min(hauteur, largeur) // 2 | 1      # impair
        if taille < 3:
            continue

        # stackBlur donne le même rendu qu'un flou gaussien, mais son coût ne
        # dépend pas de la taille du noyau (~100x plus rapide sur un grand visage).
        # Ne pas utiliser dst=visage : stackBlur « en place » sur une sous-région
        # déborde hors de la boîte. On recopie donc le résultat dans la vue.
        visage[:] = cv2.stackBlur(visage, (taille, taille))

    return image_floutee


# =============================================================================
# PARTIE 4 : APPLICATION FINALE (assemblage)
# =============================================================================
def reduire_pour_affichage(image):
    """Réduit l'image pour qu'elle tienne à l'écran (affichage seulement)."""
    h, w = image.shape[:2]
    if h <= HAUTEUR_AFFICHAGE:
        return image
    largeur = int(w * HAUTEUR_AFFICHAGE / h)
    return cv2.resize(image, (largeur, HAUTEUR_AFFICHAGE), interpolation=cv2.INTER_AREA)


def traiter_image(chemin, modele, seuil):
    """Traite une image. Retourne (originale, floutee) ou None en cas d'erreur."""
    image = load_img(chemin)
    if image is None:
        print(f"Erreur : image introuvable ou illisible : {chemin}")
        return None

    boites = detecter_visages(image, modele, seuil)
    print(f"{chemin.name} : {len(boites)} visage(s) détecté(s)")

    floutee = flouter_visages(image, boites)
    save_img(DOSSIER_RESULTATS / f"{chemin.stem}_floute.jpg", floutee)
    return image, floutee


def afficher(originale, floutee):
    """Affiche l'original et le résultat côte à côte dans une seule fenêtre.

    Retourne False si l'utilisateur appuie sur 'q' ou Échap (arrêter), True sinon.
    """
    cv2.imshow("Original | Floute", np.hstack([reduire_pour_affichage(originale),
                                               reduire_pour_affichage(floutee)]))
    touche = cv2.waitKey(0) & 0xFF
    return touche not in (ord("q"), 27)


def lister_images(chemin):
    """Retourne la liste des images à traiter : un fichier, ou un dossier et ses sous-dossiers."""
    if chemin.is_dir():
        return sorted(f for f in chemin.rglob("*") if f.suffix.lower() in EXTENSIONS)
    return [chemin]


def main(chemin, seuil, affichage):
    chemin = Path(chemin)

    # Charger le modèle DNN une seule fois pour toutes les images
    try:
        modele = initialiser_modele_dnn()
    except Exception as erreur:
        print(f"Erreur : impossible de charger le modèle DNN : {erreur}")
        return

    fichiers = lister_images(chemin)
    if not fichiers:
        print(f"Erreur : aucune image trouvée dans {chemin}")
        return

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    print(f"{len(fichiers)} image(s) à traiter."
          + (" Touche = image suivante, 'q' ou Échap = quitter." if affichage else ""))

    debut = time.perf_counter()
    traitees = 0
    try:
        for fichier in fichiers:
            resultat = traiter_image(fichier, modele, seuil)
            if resultat is None:
                continue
            traitees += 1
            if affichage and not afficher(*resultat):
                break
    finally:
        cv2.destroyAllWindows()

    duree = time.perf_counter() - debut
    print(f"{traitees} image(s) traitée(s) en {duree:.1f} s. "
          f"Résultats enregistrés dans : {DOSSIER_RESULTATS}")


# =============================================================================
# PARTIE 5 : ÉVALUATION DU MODÈLE (matrice de confusion et métriques)
# =============================================================================
# Vérité terrain : annotations officielles WIDER FACE (wider_face_*_bbx_gt.txt).
#
# Une détection est un VRAI POSITIF (VP) si elle recouvre un visage annoté avec
# un IoU >= 0.5 (IoU = aire de l'intersection / aire de l'union des deux boîtes).
# Sinon c'est un FAUX POSITIF (FP). Un visage annoté qu'aucune détection ne
# recouvre est un FAUX NÉGATIF (FN).
#
# Les VRAIS NÉGATIFS (VN) n'existent pas en détection d'objets : il faudrait
# compter toutes les zones « sans visage » correctement ignorées, qui sont en
# nombre infini. C'est pour cela qu'on utilise précision, rappel, F1 et AP
# plutôt que l'exactitude (accuracy).
#
# Les visages marqués « invalides » dans WIDER FACE (et ceux plus petits que
# --taille-min) sont ignorés : les manquer n'est pas une erreur, et une
# détection posée dessus n'est ni VP ni FP (même règle que PASCAL VOC).

def charger_annotations(dossier):
    """Lit les fichiers WIDER FACE.

    Retourne {nom_image: (boites Nx4 [x1, y1, x2, y2], invalides N booléens)}.
    Format d'un fichier : chemin de l'image, nombre de visages, puis une ligne par
    visage « x y largeur hauteur flou expression éclairage invalide occlusion pose ».
    """
    annotations = {}
    for fichier in sorted(Path(dossier).glob("wider_face_*_bbx_gt.txt")):
        lignes = fichier.read_text().splitlines()
        i = 0
        while i < len(lignes) and lignes[i].strip():
            nom = Path(lignes[i].strip()).name
            nombre = int(lignes[i + 1])
            valeurs = np.array([ligne.split()[:10] for ligne in lignes[i + 2:i + 2 + nombre]],
                               dtype=int).reshape(-1, 10)
            i += 2 + max(nombre, 1)   # une image sans visage a quand même une ligne de zéros

            x, y, larg, haut = valeurs[:, 0], valeurs[:, 1], valeurs[:, 2], valeurs[:, 3]
            boites = np.stack([x, y, x + larg, y + haut], axis=1)
            invalides = (valeurs[:, 7] == 1) | (larg <= 0) | (haut <= 0)
            annotations[nom] = (boites, invalides)
    return annotations


def calculer_iou(boite, boites):
    """IoU (Intersection over Union) entre une boîte et un tableau de boîtes."""
    x1 = np.maximum(boite[0], boites[:, 0])
    y1 = np.maximum(boite[1], boites[:, 1])
    x2 = np.minimum(boite[2], boites[:, 2])
    y2 = np.minimum(boite[3], boites[:, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aire = (boite[2] - boite[0]) * (boite[3] - boite[1])
    aires = (boites[:, 2] - boites[:, 0]) * (boites[:, 3] - boites[:, 1])
    return intersection / (aire + aires - intersection)


def apparier(boites_det, scores, boites_vt, ignorer, seuil_iou):
    """Associe chaque détection à au plus un visage annoté (la plus confiante d'abord).

    Retourne (etats, ious) : etat = 1 pour VP, 0 pour FP, -1 pour détection ignorée.
    """
    etats = np.zeros(len(scores), dtype=int)
    ious = np.zeros(len(scores))
    deja_trouve = np.zeros(len(boites_vt), dtype=bool)
    if len(boites_vt) == 0:
        return etats, ious

    for d in np.argsort(-scores):
        recouvrements = calculer_iou(boites_det[d], boites_vt)
        j = recouvrements.argmax()
        if recouvrements[j] < seuil_iou:
            continue                      # FP : ne recouvre aucun visage
        if ignorer[j]:
            etats[d] = -1                 # posée sur un visage ignoré : ne compte pas
        elif not deja_trouve[j]:
            etats[d] = 1                  # VP
            ious[d] = recouvrements[j]
            deja_trouve[j] = True
        # sinon : doublon d'un visage déjà trouvé -> FP
    return etats, ious


def courbe_precision_rappel(scores, etats, nb_visages):
    """Courbe précision-rappel : on abaisse le seuil de confiance détection par détection.

    Retourne (rappel, precision), la précision étant son enveloppe décroissante
    (interpolation « tous les points » de PASCAL VOC, utilisée aussi par WIDER FACE).
    """
    comptees = etats >= 0
    etats_tries = etats[comptees][np.argsort(-scores[comptees])]
    if nb_visages == 0 or len(etats_tries) == 0:
        return np.zeros(0), np.zeros(0)

    vp = np.cumsum(etats_tries == 1)
    fp = np.cumsum(etats_tries == 0)
    precision = vp / (vp + fp)
    return vp / nb_visages, np.maximum.accumulate(precision[::-1])[::-1]


def precision_moyenne(rappel, precision):
    """AP (Average Precision) : aire sous la courbe précision-rappel."""
    return float(np.sum(np.diff(rappel, prepend=0.0) * precision))


def calculer_metriques(scores, etats, ious, nb_visages, seuil):
    """Matrice de confusion et métriques au seuil de confiance choisi."""
    retenues = (scores > seuil) & (etats >= 0)
    vp = int(np.sum(etats[retenues] == 1))
    fp = int(np.sum(etats[retenues] == 0))
    fn = nb_visages - vp

    precision = vp / (vp + fp) if vp + fp else 0.0     # parmi les détections, combien sont justes
    rappel = vp / nb_visages if nb_visages else 0.0    # parmi les visages, combien sont trouvés
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
    courbe = courbe_precision_rappel(scores, etats, nb_visages)

    return {
        "VP": vp, "FP": fp, "FN": fn, "Visages": nb_visages,
        "Precision": precision, "Rappel": rappel, "F1": f1,
        "IoU": float(ious[retenues & (etats == 1)].mean()) if vp else 0.0,
        "AP": precision_moyenne(*courbe),
        "Courbe": courbe,
    }


# --- Dessin du rapport (tableau de bord) -------------------------------------
# Tout est dessiné ECHELLE fois plus grand puis réduit : bords arrondis et textes lissés.
# Les coordonnées passées aux fonctions ci-dessous sont celles de l'image finale.
ECHELLE = 2
LARGEUR_RAPPORT, HAUTEUR_RAPPORT = 1400, 832

# Palette (BGR)
FOND = (250, 247, 244)
CARTE = (255, 255, 255)
BORDURE = (232, 226, 221)
BANDEAU = (59, 41, 30)
TEXTE = (55, 41, 31)
TEXTE_DOUX = (128, 114, 107)
GRILLE = (238, 233, 229)
GRIS = (200, 196, 192)
BLEU = (235, 99, 37)
ORANGE = (11, 158, 245)
VIOLET = (237, 58, 124)
VERT = (74, 163, 22)
VERT_CLAIR = (22, 204, 132)
ROUGE = (68, 68, 239)
CYAN = (178, 145, 8)


def sans_accents(texte):
    """cv2.putText ne sait pas dessiner les accents : « Précision » -> « Precision »."""
    return unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()


def _pt(x, y):
    """Point de l'image finale -> point de l'image agrandie."""
    return int(round(x * ECHELLE)), int(round(y * ECHELLE))


def melanger(couleur1, couleur2, t):
    """Couleur intermédiaire : t = 0 -> couleur1, t = 1 -> couleur2."""
    t = min(max(t, 0.0), 1.0)
    return tuple(int(a + (b - a) * t) for a, b in zip(couleur1, couleur2))


def couleur_score(valeur):
    """Rouge (< 0.25), orange (< 0.5), vert clair (< 0.75), vert (>= 0.75)."""
    for limite, couleur in ((0.25, ROUGE), (0.5, ORANGE), (0.75, VERT_CLAIR)):
        if valeur < limite:
            return couleur
    return VERT


def ecrire(image, texte, x, y, taille=0.5, couleur=TEXTE, gras=False, align="gauche", epaisseur=1):
    """Écrit un texte ; align = « gauche », « centre » ou « droite » par rapport à x."""
    texte = sans_accents(texte)
    fonte = cv2.FONT_HERSHEY_DUPLEX if gras else cv2.FONT_HERSHEY_SIMPLEX
    taille_px, epaisseur_px = taille * ECHELLE, epaisseur * ECHELLE
    largeur = cv2.getTextSize(texte, fonte, taille_px, epaisseur_px)[0][0]
    decalage = {"gauche": 0, "centre": largeur / 2, "droite": largeur}[align]
    cv2.putText(image, texte, (int(x * ECHELLE - decalage), int(y * ECHELLE)), fonte,
                taille_px, couleur, epaisseur_px, cv2.LINE_AA)


def ecrire_vertical(image, texte, cx, cy, taille=0.5, couleur=TEXTE, gras=False):
    """Écrit un texte tourné de 90° (lu de bas en haut), centré sur (cx, cy)."""
    texte = sans_accents(texte)
    fonte = cv2.FONT_HERSHEY_DUPLEX if gras else cv2.FONT_HERSHEY_SIMPLEX
    taille_px = taille * ECHELLE
    (largeur, hauteur), base = cv2.getTextSize(texte, fonte, taille_px, ECHELLE)
    calque = np.zeros((hauteur + base + 2 * ECHELLE, largeur + 2 * ECHELLE), np.uint8)
    cv2.putText(calque, texte, (ECHELLE, hauteur + ECHELLE), fonte, taille_px, 255,
                ECHELLE, cv2.LINE_AA)
    calque = cv2.rotate(calque, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = calque.shape
    x, y = int(cx * ECHELLE - w / 2), int(cy * ECHELLE - h / 2)
    zone = image[y:y + h, x:x + w]
    alpha = calque[..., None] / 255.0
    zone[:] = (zone * (1 - alpha) + np.array(couleur) * alpha).astype(np.uint8)


def rectangle_arrondi(image, x1, y1, x2, y2, couleur, rayon=14):
    """Rectangle plein aux coins arrondis."""
    (x1, y1), (x2, y2) = _pt(x1, y1), _pt(x2, y2)
    if x2 <= x1 or y2 <= y1:
        return
    r = min(int(rayon * ECHELLE), (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(image, (x1 + r, y1), (x2 - r, y2), couleur, -1)
    cv2.rectangle(image, (x1, y1 + r), (x2, y2 - r), couleur, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(image, (cx, cy), r, couleur, -1, cv2.LINE_AA)


def barre(image, x1, y, x2, valeur, couleur, hauteur=8):
    """Barre de progression : fond gris + partie remplie proportionnelle à la valeur (0 à 1)."""
    rectangle_arrondi(image, x1, y, x2, y + hauteur, GRILLE, hauteur / 2)
    remplie = x1 + (x2 - x1) * min(max(valeur, 0.0), 1.0)
    rectangle_arrondi(image, x1, y, remplie, y + hauteur, couleur, hauteur / 2)


def dessiner_cartes(image, cartes):
    """Cartes blanches avec une ombre douce. cartes = liste de (x1, y1, x2, y2)."""
    ombre = np.zeros(image.shape[:2], np.float32)
    for x1, y1, x2, y2 in cartes:
        rectangle_arrondi(ombre, x1, y1 + 4, x2, y2 + 4, 1.0)
    ombre = cv2.GaussianBlur(ombre, (0, 0), 8 * ECHELLE)
    image[:] = (image * (1 - 0.10 * ombre[..., None])).astype(np.uint8)

    for x1, y1, x2, y2 in cartes:
        rectangle_arrondi(image, x1 - 1, y1 - 1, x2 + 1, y2 + 1, BORDURE)
        rectangle_arrondi(image, x1, y1, x2, y2, CARTE)


def nombre(n):
    """35759 -> « 35 759 »."""
    return f"{n:,}".replace(",", " ")


def dessiner_indicateurs(image, total, cartes):
    """Les 5 cartes du haut : valeur en %, barre de progression et formule."""
    indicateurs = [
        ("PRÉCISION", total["Precision"], "VP / (VP + FP)", BLEU),
        ("RAPPEL", total["Rappel"], "VP / (VP + FN)", ORANGE),
        ("SCORE F1", total["F1"], "2 x P x R / (P + R)", VIOLET),
        ("AP", total["AP"], "aire sous la courbe P-R", VERT),
        ("IoU MOYEN", total["IoU"], "cadrage des vrais positifs", CYAN),
    ]
    for (x1, y1, x2, _), (nom, valeur, formule, couleur) in zip(cartes, indicateurs):
        rectangle_arrondi(image, x1 + 18, y1 + 20, x1 + 23, y1 + 40, couleur, 2)
        ecrire(image, nom, x1 + 32, y1 + 36, 0.5, TEXTE_DOUX, gras=True)
        ecrire(image, f"{valeur * 100:.1f} %", x1 + 18, y1 + 84, 1.25, TEXTE, gras=True,
               epaisseur=2)
        barre(image, x1 + 18, y1 + 98, x2 - 18, valeur, couleur)
        ecrire(image, formule, x1 + 18, y1 + 123, 0.42, TEXTE_DOUX)


def dessiner_matrice(image, m, x1, y1):
    """Matrice de confusion : couleur de chaque case d'autant plus forte que sa part est grande."""
    ecrire(image, "Matrice de confusion", x1 + 22, y1 + 38, 0.7, gras=True)

    gx, gy, cl, ch = x1 + 95, y1 + 105, 170, 112      # coin de la grille et taille des cases
    ecrire(image, "PRÉDICTION", gx + cl, gy - 40, 0.45, TEXTE_DOUX, gras=True, align="centre")
    ecrire(image, "Visage", gx + cl / 2, gy - 14, 0.5, align="centre")
    ecrire(image, "Pas de visage", gx + 1.5 * cl, gy - 14, 0.5, align="centre")
    ecrire_vertical(image, "RÉALITÉ", x1 + 40, gy + ch, 0.45, TEXTE_DOUX, gras=True)
    ecrire_vertical(image, "Visage", gx - 18, gy + ch / 2, 0.5)
    ecrire_vertical(image, "Pas de visage", gx - 18, gy + 1.5 * ch, 0.5)

    reels, predits = m["VP"] + m["FN"], m["VP"] + m["FP"]
    cases = [  # (ligne, colonne, code, valeur, part, base de la part, couleur)
        (0, 0, "VP", m["VP"], m["VP"] / reels if reels else 0, "des visages", VERT),
        (0, 1, "FN", m["FN"], m["FN"] / reels if reels else 0, "des visages", ROUGE),
        (1, 0, "FP", m["FP"], m["FP"] / predits if predits else 0, "des detections", ROUGE),
    ]
    for ligne, colonne, code, valeur, part, base, couleur in cases:
        cx1, cy1 = gx + colonne * cl + 4, gy + ligne * ch + 4
        cx2, cy2 = cx1 + cl - 8, cy1 + ch - 8
        intensite = 0.12 + 0.88 * part
        texte = CARTE if intensite > 0.55 else TEXTE
        rectangle_arrondi(image, cx1, cy1, cx2, cy2, melanger(CARTE, couleur, intensite), 10)
        ecrire(image, code, cx1 + 12, cy1 + 24, 0.55, texte, gras=True)
        ecrire(image, nombre(valeur), (cx1 + cx2) / 2, cy1 + 66, 1.0, texte, gras=True,
               align="centre", epaisseur=2)
        ecrire(image, f"{part * 100:.1f} % {base}", (cx1 + cx2) / 2, cy1 + 92, 0.4, texte,
               align="centre")

    cx1, cy1 = gx + cl + 4, gy + ch + 4
    rectangle_arrondi(image, cx1, cy1, cx1 + cl - 8, cy1 + ch - 8, (240, 238, 236), 10)
    ecrire(image, "VN", cx1 + 12, cy1 + 24, 0.55, TEXTE_DOUX, gras=True)
    ecrire(image, "n/a", cx1 + (cl - 8) / 2, cy1 + 66, 1.0, GRIS, gras=True, align="centre",
           epaisseur=2)
    ecrire(image, "non defini", cx1 + (cl - 8) / 2, cy1 + 92, 0.4, TEXTE_DOUX, align="centre")

    ecrire(image, f"{nombre(reels)} visages annotés   |   {nombre(predits)} détections",
           gx + cl, gy + 2 * ch + 32, 0.45, TEXTE_DOUX, align="centre")


def dessiner_courbe(image, m, seuil, x1, y1, x2, y2):
    """Courbe précision-rappel ; la surface colorée sous la courbe est l'AP."""
    ecrire(image, "Précision-rappel", x1 + 22, y1 + 38, 0.7, gras=True)
    rectangle_arrondi(image, x2 - 150, y1 + 18, x2 - 20, y1 + 48, melanger(CARTE, VERT, 0.15), 15)
    ecrire(image, f"AP = {m['AP']:.3f}", x2 - 85, y1 + 39, 0.5, VERT, gras=True, align="centre")

    gx1, gy1, gx2, gy2 = x1 + 80, y1 + 72, x2 - 28, y2 - 62    # zone du graphique
    for k in range(5):
        t = k / 4
        x, y = gx1 + t * (gx2 - gx1), gy2 - t * (gy2 - gy1)
        cv2.line(image, _pt(gx1, y), _pt(gx2, y), GRILLE, ECHELLE, cv2.LINE_AA)
        cv2.line(image, _pt(x, gy1), _pt(x, gy2), GRILLE, ECHELLE, cv2.LINE_AA)
        ecrire(image, f"{t:.2f}", gx1 - 10, y + 5, 0.4, TEXTE_DOUX, align="droite")
        ecrire(image, f"{t:.2f}", x, gy2 + 22, 0.4, TEXTE_DOUX, align="centre")
    ecrire(image, "Rappel", (gx1 + gx2) / 2, gy2 + 48, 0.5, TEXTE_DOUX, align="centre")
    ecrire_vertical(image, "Précision", x1 + 24, (gy1 + gy2) / 2, 0.5, TEXTE_DOUX)

    rappel, precision = m["Courbe"]
    if len(rappel):
        # Courbe en escalier : (r0, p1), (r1, p1), (r1, p2), (r2, p2), ...
        r = np.repeat(np.concatenate(([0.0], rappel)), 2)[1:-1]
        p = np.repeat(precision, 2)
        xs, ys = gx1 + r * (gx2 - gx1), gy2 - p * (gy2 - gy1)
        points = (np.stack([xs, ys], axis=1) * ECHELLE).astype(np.int32)
        contour = np.vstack([points, [_pt(xs[-1], gy2), _pt(gx1, gy2)]]).astype(np.int32)

        calque = image.copy()
        cv2.fillPoly(calque, [contour], VERT, cv2.LINE_AA)
        image[:] = cv2.addWeighted(calque, 0.18, image, 0.82, 0)
        cv2.polylines(image, [points], False, VERT, 2 * ECHELLE, cv2.LINE_AA)

    # Point de fonctionnement : là où se trouve le modèle avec le seuil choisi
    px, py = gx1 + m["Rappel"] * (gx2 - gx1), gy2 - m["Precision"] * (gy2 - gy1)
    cv2.circle(image, _pt(px, py), 8 * ECHELLE, CARTE, -1, cv2.LINE_AA)
    cv2.circle(image, _pt(px, py), 6 * ECHELLE, BLEU, -1, cv2.LINE_AA)
    a_droite = px < gx2 - 120
    ecrire(image, f"seuil {seuil:.2f}", px + (14 if a_droite else -14), py + 24, 0.45, BLEU,
           gras=True, align="gauche" if a_droite else "droite")


def dessiner_categories(image, par_categorie, x1, y1, x2, y2):
    """Barres horizontales de l'AP par catégorie (meilleures et moins bonnes si trop nombreuses)."""
    ecrire(image, "AP par catégorie", x1 + 22, y1 + 38, 0.7, gras=True)

    lignes = sorted(par_categorie.items(), key=lambda item: -item[1]["AP"])
    if len(lignes) > MAX_BARRES:
        moitie = MAX_BARRES // 2
        sous_titre = f"{moitie} meilleures et {moitie} moins bonnes sur {len(lignes)}"
        lignes = lignes[:moitie] + [None] + lignes[-moitie:]
    else:
        sous_titre = f"{len(lignes)} catégorie(s)"
    ecrire(image, sous_titre, x1 + 22, y1 + 62, 0.42, TEXTE_DOUX)

    y = y1 + 96
    pas = min(34, (y2 - 18 - y) / len(lignes))
    for ligne in lignes:
        if ligne is None:      # séparation entre meilleures et moins bonnes
            for k in range(3):
                cv2.circle(image, _pt(x1 + 30 + k * 10, y - 2), 2 * ECHELLE, GRIS, -1, cv2.LINE_AA)
        else:
            nom, m = ligne
            ecrire(image, nom.split("--", 1)[-1].replace("_", " ")[:18], x1 + 22, y + 4, 0.45)
            barre(image, x1 + 180, y - 5, x2 - 72, m["AP"], couleur_score(m["AP"]))
            ecrire(image, f"{m['AP']:.2f}", x2 - 22, y + 4, 0.45, gras=True, align="droite")
        y += pas


def dessiner_legende(image, seuil_iou, x1, y1):
    """Rappel des définitions, sur deux colonnes."""
    ecrire(image, "Comment lire ces résultats", x1 + 22, y1 + 36, 0.6, gras=True)
    definitions = [
        (VERT, "VP  vrai positif", f"détection qui recouvre un visage annoté (IoU >= {seuil_iou:.2f})"),
        (ROUGE, "FP  faux positif", "détection là où il n'y a pas de visage"),
        (ROUGE, "FN  faux négatif", "visage annoté que le modèle n'a pas trouvé"),
        (GRIS, "VN  vrai négatif", "non défini : les zones sans visage sont innombrables"),
        (BLEU, "Précision", "part des détections qui sont de vrais visages"),
        (ORANGE, "Rappel", "part des visages annotés que le modèle trouve"),
        (VIOLET, "F1  /  AP", "compromis précision-rappel  /  aire sous la courbe P-R"),
        (CYAN, "IoU", "intersection / union de la boîte détectée et de la vraie"),
    ]
    for k, (couleur, terme, explication) in enumerate(definitions):
        x, y = x1 + 22 + (k // 4) * 680, y1 + 68 + (k % 4) * 23
        cv2.circle(image, _pt(x + 5, y - 5), 5 * ECHELLE, couleur, -1, cv2.LINE_AA)
        ecrire(image, terme, x + 20, y, 0.45, gras=True)
        ecrire(image, explication, x + 175, y, 0.42, TEXTE_DOUX)


def dessiner_rapport(total, par_categorie, seuil, seuil_iou, temps_image, nom_jeu):
    """Tableau de bord : indicateurs, matrice de confusion, courbe P-R, AP par catégorie."""
    image = np.full((HAUTEUR_RAPPORT * ECHELLE, LARGEUR_RAPPORT * ECHELLE, 3), FOND, np.uint8)

    # Bandeau de titre
    cv2.rectangle(image, (0, 0), _pt(LARGEUR_RAPPORT, 92), BANDEAU, -1)
    ecrire(image, "Évaluation du modèle de détection de visages", 32, 46, 0.95, CARTE, gras=True)
    ecrire(image, f"{nom_jeu}   |   {nombre(total['Images'])} images   |   "
                  f"{nombre(total['Visages'])} visages annotés   |   seuil de confiance {seuil:.2f}"
                  f"   |   IoU >= {seuil_iou:.2f}   |   {temps_image * 1000:.0f} ms par image",
           32, 76, 0.5, (210, 200, 190))

    # Emplacement des cartes
    largeur = (LARGEUR_RAPPORT - 40 - 4 * 20) / 5
    indicateurs = [(20 + k * (largeur + 20), 112, 20 + k * (largeur + 20) + largeur, 242)
                   for k in range(5)]
    matrice, courbe, categories = (20, 262, 470, 642), (490, 262, 940, 642), (960, 262, 1380, 642)
    legende = (20, 662, 1380, 812)
    dessiner_cartes(image, indicateurs + [matrice, courbe, categories, legende])

    dessiner_indicateurs(image, total, indicateurs)
    dessiner_matrice(image, total, *matrice[:2])
    dessiner_courbe(image, total, seuil, *courbe)
    dessiner_categories(image, par_categorie, *categories)
    dessiner_legende(image, seuil_iou, *legende[:2])

    return cv2.resize(image, (LARGEUR_RAPPORT, HAUTEUR_RAPPORT), interpolation=cv2.INTER_AREA)


def afficher_console(total, par_categorie, seuil, seuil_iou, ignorees):
    """Affiche la matrice de confusion et les métriques dans le terminal."""
    print(f"\n=== MATRICE DE CONFUSION (seuil {seuil:.2f}, IoU >= {seuil_iou:.2f}) ===")
    print(f"{'':>16}{'Prédit visage':>16}{'Prédit rien':>14}")
    print(f"{'Visage réel':>16}{'VP = ' + str(total['VP']):>16}{'FN = ' + str(total['FN']):>14}")
    print(f"{'Pas de visage':>16}{'FP = ' + str(total['FP']):>16}{'VN = n/a':>14}")

    print("\n=== MÉTRIQUES ===")
    entete = f"{'Catégorie':<30}{'Images':>7}{'Visages':>9}{'VP':>6}{'FP':>6}{'FN':>6}" \
             f"{'Précision':>11}{'Rappel':>8}{'F1':>7}{'AP':>7}{'IoU':>7}"
    print(entete)
    print("-" * len(entete))
    for nom, m in list(par_categorie.items()) + [("TOTAL", total)]:
        print(f"{nom[:29]:<30}{m['Images']:>7}{m['Visages']:>9}{m['VP']:>6}{m['FP']:>6}{m['FN']:>6}"
              f"{m['Precision']:>11.3f}{m['Rappel']:>8.3f}{m['F1']:>7.3f}{m['AP']:>7.3f}"
              f"{m['IoU']:>7.3f}")
    if ignorees:
        print(f"\nImages sans annotation (non évaluées) : {', '.join(ignorees)}")


def enregistrer_csv(chemin, total, par_categorie):
    """Enregistre toutes les métriques (une ligne par catégorie) pour Excel / LibreOffice."""
    champs = ["Categorie", "Images", "Visages", "VP", "FP", "FN",
              "Precision", "Rappel", "F1", "AP", "IoU"]
    with open(chemin, "w", newline="", encoding="utf-8-sig") as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=champs, delimiter=";")
        ecrivain.writeheader()
        for nom, m in list(par_categorie.items()) + [("TOTAL", total)]:
            ecrivain.writerow({"Categorie": nom, **{c: m[c] for c in champs[1:]}})


def evaluer(chemin, seuil, seuil_iou, taille_min, dossier_annotations, nombre, affichage):
    """Évalue le modèle sur un dossier d'images annotées et affiche le rapport."""
    annotations = charger_annotations(dossier_annotations)
    if not annotations:
        print(f"Erreur : aucun fichier wider_face_*_bbx_gt.txt dans {dossier_annotations}")
        return

    try:
        modele = initialiser_modele_dnn()
    except Exception as erreur:
        print(f"Erreur : impossible de charger le modèle DNN : {erreur}")
        return

    fichiers = lister_images(Path(chemin))
    ignorees = [f.name for f in fichiers if f.name not in annotations]
    fichiers = [f for f in fichiers if f.name in annotations]
    if nombre and nombre < len(fichiers):
        fichiers = sorted(random.Random(GRAINE).sample(fichiers, nombre))
    print(f"Évaluation sur {len(fichiers)} image(s) de {chemin} ...")

    # Une catégorie = le dossier qui contient l'image
    donnees = {}          # catégorie -> listes de scores / états / IoU + compteurs
    duree = 0.0
    for fichier in fichiers:
        image = load_img(fichier)
        if image is None:
            ignorees.append(fichier.name)
            continue

        debut = time.perf_counter()
        boites, scores = detecter_visages_scores(image, modele, SEUIL_MIN_AP)
        duree += time.perf_counter() - debut

        boites_vt, invalides = annotations[fichier.name]
        trop_petits = np.minimum(boites_vt[:, 2] - boites_vt[:, 0],
                                 boites_vt[:, 3] - boites_vt[:, 1]) < taille_min
        ignorer = invalides | trop_petits
        etats, ious = apparier(boites, scores, boites_vt, ignorer, seuil_iou)

        cat = donnees.setdefault(fichier.parent.name, {"scores": [], "etats": [], "ious": [],
                                                       "visages": 0, "images": 0})
        cat["scores"].append(scores)
        cat["etats"].append(etats)
        cat["ious"].append(ious)
        cat["visages"] += int(np.sum(~ignorer))
        cat["images"] += 1

    if not donnees:
        print(f"Erreur : aucune image annotée trouvée dans {chemin}")
        return

    def resumer(groupes):
        scores = np.concatenate([s for g in groupes for s in g["scores"]])
        etats = np.concatenate([e for g in groupes for e in g["etats"]])
        ious = np.concatenate([i for g in groupes for i in g["ious"]])
        m = calculer_metriques(scores, etats, ious, sum(g["visages"] for g in groupes), seuil)
        m["Images"] = sum(g["images"] for g in groupes)
        return m

    def ordre_naturel(nom):
        """« 2--Demonstration » avant « 10--People_Marching » (tri par numéro WIDER)."""
        numero = nom.split("--")[0]
        return (int(numero) if numero.isdigit() else float("inf"), nom)

    par_categorie = {nom: resumer([donnees[nom]]) for nom in sorted(donnees, key=ordre_naturel)}
    total = resumer(list(donnees.values()))
    temps_image = duree / total["Images"]

    afficher_console(total, par_categorie, seuil, seuil_iou, ignorees)

    rapport = dessiner_rapport(total, par_categorie, seuil, seuil_iou, temps_image,
                               Path(chemin).name)
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    save_img(DOSSIER_RESULTATS / "evaluation.png", rapport)
    enregistrer_csv(DOSSIER_RESULTATS / "evaluation.csv", total, par_categorie)
    print(f"\nRapport enregistré dans : {DOSSIER_RESULTATS / 'evaluation.png'} "
          f"et {DOSSIER_RESULTATS / 'evaluation.csv'}")

    if affichage:
        # Fenêtre redimensionnable : le rapport (1400 x 832) peut dépasser un petit écran
        cv2.namedWindow("Evaluation du modele", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow("Evaluation du modele", rapport)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Détection et floutage de visages.")
    parser.add_argument("chemin", nargs="?",
                        help="une image ou un dossier d'images "
                             f"(avec --evaluer, défaut : {DOSSIER_EVALUATION})")
    parser.add_argument("--seuil", type=float, default=SEUIL_CONFIANCE,
                        help=f"seuil de confiance de la détection (défaut : {SEUIL_CONFIANCE})")
    parser.add_argument("--sans-affichage", action="store_true",
                        help="ne pas ouvrir de fenêtres (traitement par lot)")
    parser.add_argument("--evaluer", action="store_true",
                        help="comparer aux annotations : matrice de confusion et métriques")
    parser.add_argument("--iou", type=float, default=SEUIL_IOU,
                        help=f"IoU minimal pour qu'une détection soit correcte (défaut : {SEUIL_IOU})")
    parser.add_argument("--taille-min", type=int, default=0,
                        help="ignorer les visages annotés plus petits que N pixels (défaut : 0)")
    parser.add_argument("--annotations", default=DOSSIER_ANNOTATIONS,
                        help="dossier des fichiers wider_face_*_bbx_gt.txt")
    parser.add_argument("--nombre", type=int, default=0,
                        help="évaluer seulement N images tirées au hasard (défaut : toutes)")
    args = parser.parse_args()

    if args.evaluer:
        evaluer(args.chemin or DOSSIER_EVALUATION, args.seuil, args.iou, args.taille_min,
                args.annotations, args.nombre, not args.sans_affichage)
    elif args.chemin:
        main(args.chemin, args.seuil, not args.sans_affichage)
    else:
        parser.error("indiquer une image ou un dossier (ou utiliser --evaluer)")
