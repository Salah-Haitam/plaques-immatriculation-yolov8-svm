package ma.emsi.plaques.ml

import org.opencv.core.Mat
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * PHASE 1 : prétraitement. Traduction ligne à ligne de src/preprocessing.py (fichier figé).
 */
object Pretraitement {
    const val IMG_SIZE = 320              // config.IMG_SIZE
    const val COULEUR_BANDES = 114.0      // config.COULEUR_BANDES
    const val HAUTEUR_PLAQUE = 80         // preprocessing.HAUTEUR_PLAQUE

    /** (echelle, decalage_x, decalage_y) : pour remettre les boîtes dans l'image d'origine. */
    data class Infos(val echelle: Double, val dx: Int, val dy: Int)

    /** Réduit l'image en 320 x 320 sans la déformer (bandes grises 114). */
    fun redimensionner320(image: Mat, taille: Int = IMG_SIZE): Pair<Mat, Infos> {
        val h = image.rows()
        val w = image.cols()
        val echelle = min(taille.toDouble() / w, taille.toDouble() / h)
        val nw = Py.round(w * echelle)
        val nh = Py.round(h * echelle)
        val reduite = Mat()
        Imgproc.resize(image, reduite, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val dx = (taille - nw) / 2
        val dy = (taille - nh) / 2
        val fond = Mat(taille, taille, image.type(), Scalar(COULEUR_BANDES, COULEUR_BANDES, COULEUR_BANDES))
        reduite.copyTo(fond.submat(dy, dy + nh, dx, dx + nw))
        reduite.release()
        return fond to Infos(echelle, dx, dy)
    }

    /**
     * Boîte 320 x 320 -> boîte dans l'image ORIGINALE.
     * Les coordonnées de YOLO sont des float32 : comme dans NumPy, le calcul reste en float32.
     */
    fun boiteVersOriginale(b: FloatArray, infos: Infos, hauteur: Int, largeur: Int): IntArray {
        val e = infos.echelle.toFloat()
        val x1 = (b[0] - infos.dx) / e
        val x2 = (b[2] - infos.dx) / e
        val y1 = (b[1] - infos.dy) / e
        val y2 = (b[3] - infos.dy) / e
        return intArrayOf(
            max(0f, floor(x1)).toInt(), max(0f, floor(y1)).toInt(),
            min(largeur.toFloat(), ceil(x2)).toInt(), min(hauteur.toFloat(), ceil(y2)).toInt(),
        )
    }

    /** Plaque rognée -> hauteur fixe (largeur proportionnelle). */
    fun normaliserHauteur(plaque: Mat, hauteur: Int = HAUTEUR_PLAQUE): Mat {
        val h = plaque.rows()
        val w = plaque.cols()
        val nw = max(1, Py.round(w.toDouble() * hauteur / h))
        val interpolation = if (h < hauteur) Imgproc.INTER_CUBIC else Imgproc.INTER_AREA
        val sortie = Mat()
        Imgproc.resize(plaque, sortie, Size(nw.toDouble(), hauteur.toDouble()), 0.0, 0.0, interpolation)
        return sortie
    }

    private val noyau by lazy { Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(2.0, 2.0)) }

    /** Érosion puis dilatation (noyau 2 x 2). */
    fun ouverture(binaire: Mat): Mat = Mat().also { Imgproc.morphologyEx(binaire, it, Imgproc.MORPH_OPEN, noyau) }

    /** Dilatation puis érosion (noyau 2 x 2). */
    fun fermeture(binaire: Mat): Mat = Mat().also { Imgproc.morphologyEx(binaire, it, Imgproc.MORPH_CLOSE, noyau) }
}
