package ma.emsi.plaques.ml

import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Descripteur HOG de src/features.py : skimage.feature.hog(image, orientations=9, pixels_per_cell=(5, 5),
 * cells_per_block=(2, 2), block_norm="L2-Hys") sur une image 20 x 20, puis conversion en float32 (324 valeurs).
 *
 * Même calcul que scikit-image, étape par étape (plan : mobile/outils/reference_numpy.py, identique au bit près
 * à scikit-image sur 408 caractères) :
 *   - gradients centrés (bords à 0), norme et angle non signé dans [0, 180[ ;
 *   - histogramme par cellule de 5 x 5 px : somme en float 32 bits, divisée par 25 (code Cython de skimage) ;
 *   - normalisation L2-Hys par bloc de 2 x 2 cellules (eps = 1e-5, écrêtage à 0,2).
 */
object Hog {
    private const val ORIENTATIONS = 9
    private const val CELLULE = 5
    private const val BLOC = 2
    private const val EPS = 1e-5
    const val TAILLE = 20
    const val DIMENSION = 324

    fun calculer(image: ByteArray, taille: Int = TAILLE): FloatArray {
        val n = taille
        val img = DoubleArray(n * n) { (image[it].toInt() and 0xFF).toDouble() }
        val magnitude = DoubleArray(n * n)
        val orientation = DoubleArray(n * n)
        for (y in 0 until n) for (x in 0 until n) {
            val gLig = if (y in 1 until n - 1) img[(y + 1) * n + x] - img[(y - 1) * n + x] else 0.0
            val gCol = if (x in 1 until n - 1) img[y * n + x + 1] - img[y * n + x - 1] else 0.0
            magnitude[y * n + x] = hypot(gCol, gLig)
            orientation[y * n + x] = Py.mod(atan2(gLig, gCol) * (180.0 / Math.PI), 180.0)
        }

        val nCel = n / CELLULE
        val hist = DoubleArray(nCel * nCel * ORIENTATIONS)     // [ligne][colonne][orientation]
        val pas = 180.0 / ORIENTATIONS
        for (i in 0 until ORIENTATIONS) {
            val debut = (pas * (i + 1)).toFloat().toDouble()
            val fin = (pas * i).toFloat().toDouble()
            for (r in 0 until nCel) for (c in 0 until nCel) {
                var total = 0f
                for (y in r * CELLULE until r * CELLULE + CELLULE) for (x in c * CELLULE until c * CELLULE + CELLULE) {
                    val o = orientation[y * n + x]
                    if (o >= debut || o < fin) continue
                    total = (total.toDouble() + magnitude[y * n + x]).toFloat()
                }
                hist[(r * nCel + c) * ORIENTATIONS + i] = (total / (CELLULE * CELLULE).toFloat()).toDouble()
            }
        }

        val sortie = FloatArray(DIMENSION)
        var k = 0
        val bloc = DoubleArray(BLOC * BLOC * ORIENTATIONS)
        for (r in 0..nCel - BLOC) for (c in 0..nCel - BLOC) {
            var j = 0
            for (br in 0 until BLOC) for (bc in 0 until BLOC) for (o in 0 until ORIENTATIONS) {
                bloc[j++] = hist[((r + br) * nCel + c + bc) * ORIENTATIONS + o]
            }
            var s = 0.0
            for (v in bloc) s += v * v
            var norme = sqrt(s + EPS * EPS)
            for (t in bloc.indices) bloc[t] = min(bloc[t] / norme, 0.2)
            s = 0.0
            for (v in bloc) s += v * v
            norme = sqrt(s + EPS * EPS)
            for (v in bloc) sortie[k++] = (v / norme).toFloat()
        }
        return sortie
    }
}
