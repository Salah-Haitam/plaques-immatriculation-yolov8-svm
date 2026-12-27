"""
reference_numpy.py — HOG et SVM réécrits en NumPy pur, pas à pas.

C'est le « plan » exact du code Kotlin de l'application (ml/Hog.kt, ml/Svm.kt) :
mêmes formules, même ordre des calculs. On vérifie ici qu'il redonne les
sorties de scikit-image (hog) et de scikit-learn (SVC), puis le test de parité
compare le téléphone au PC.

Rien ici ne modifie la chaîne figée : ce fichier ne fait que la relire.
"""
import numpy as np

# Réglages HOG de src/features.py (9 orientations, cellules 5x5, blocs 2x2, L2-Hys)
ORIENTATIONS, CELLULE, BLOC, EPS = 9, 5, 2, 1e-5


def hog(image):
    """Image 20x20 uint8 -> 324 valeurs float32 (comme skimage.feature.hog)."""
    img = np.asarray(image, dtype=np.float64)
    H, W = img.shape
    g_lig = np.zeros_like(img)
    g_col = np.zeros_like(img)
    g_lig[1:-1, :] = img[2:, :] - img[:-2, :]
    g_col[:, 1:-1] = img[:, 2:] - img[:, :-2]
    magnitude = np.hypot(g_col, g_lig)
    orientation = np.rad2deg(np.arctan2(g_lig, g_col)) % 180

    n_lig, n_col = H // CELLULE, W // CELLULE
    hist = np.zeros((n_lig, n_col, ORIENTATIONS))
    pas = 180.0 / ORIENTATIONS
    for i in range(ORIENTATIONS):
        debut = np.float32(pas * (i + 1))      # bornes en float 32 bits (code Cython de skimage)
        fin = np.float32(pas * i)
        for r in range(n_lig):
            for c in range(n_col):
                total = np.float32(0.0)
                for y in range(r * CELLULE, r * CELLULE + CELLULE):
                    for x in range(c * CELLULE, c * CELLULE + CELLULE):
                        o = orientation[y, x]
                        if o >= debut or o < fin:
                            continue
                        total = np.float32(np.float64(total) + magnitude[y, x])
                hist[r, c, i] = np.float32(total / np.float32(CELLULE * CELLULE))

    sortie = []
    for r in range(n_lig - BLOC + 1):
        for c in range(n_col - BLOC + 1):
            bloc = hist[r:r + BLOC, c:c + BLOC, :]
            out = bloc / np.sqrt(np.sum(bloc ** 2) + EPS ** 2)
            out = np.minimum(out, 0.2)
            out = out / np.sqrt(np.sum(out ** 2) + EPS ** 2)
            sortie.append(out.ravel())
    return np.concatenate(sortie).astype(np.float32)


class SvmRbf:
    """Décision d'un SVC RBF « un contre un » de scikit-learn (libsvm), sans scikit-learn."""

    def __init__(self, svc):
        self.vecteurs = np.asarray(svc.support_vectors_, dtype=np.float64)
        self.coef = np.asarray(svc._dual_coef_, dtype=np.float64)          # (n_classes - 1, n_SV)
        self.intercept = np.asarray(svc._intercept_, dtype=np.float64)     # = -rho, une valeur par paire
        self.n_support = np.asarray(svc.n_support_, dtype=np.int64)
        self.gamma = float(svc._gamma)
        self.classes = [str(c) for c in svc.classes_]

    def decisions_paires(self, x):
        """Valeur de décision de chaque paire (i < j), dans l'ordre de libsvm."""
        x = np.asarray(x, dtype=np.float64)
        noyau = np.array([np.exp(-self.gamma * float(np.sum((x - v) ** 2))) for v in self.vecteurs])
        debut = np.concatenate([[0], np.cumsum(self.n_support)])
        n = len(self.classes)
        dec = []
        p = 0
        for i in range(n):
            for j in range(i + 1, n):
                si, sj = debut[i], debut[j]
                s = np.dot(self.coef[j - 1, si:si + self.n_support[i]], noyau[si:si + self.n_support[i]])
                s += np.dot(self.coef[i, sj:sj + self.n_support[j]], noyau[sj:sj + self.n_support[j]])
                dec.append(s + self.intercept[p])
                p += 1
        return np.array(dec)

    def scores(self, x):
        """decision_function (forme « ovr ») : votes + confiances ramenées dans ]-1/3, 1/3[."""
        dec = self.decisions_paires(x)
        n = len(self.classes)
        votes, conf = np.zeros(n), np.zeros(n)
        k = 0
        for i in range(n):
            for j in range(i + 1, n):
                conf[i] -= -dec[k]
                conf[j] += -dec[k]
                if dec[k] < 0:
                    votes[j] += 1
                else:
                    votes[i] += 1
                k += 1
        return votes + conf / (3 * (np.abs(conf) + 1))

    def predire(self, x):
        """predict() de libsvm : vote majoritaire, égalité -> la 1re classe."""
        dec = self.decisions_paires(x)
        n = len(self.classes)
        votes = np.zeros(n, dtype=int)
        k = 0
        for i in range(n):
            for j in range(i + 1, n):
                votes[i if dec[k] > 0 else j] += 1
                k += 1
        return self.classes[int(np.argmax(votes))]
