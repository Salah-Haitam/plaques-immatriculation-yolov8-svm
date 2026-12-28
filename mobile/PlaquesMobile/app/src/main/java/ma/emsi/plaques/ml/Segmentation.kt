package ma.emsi.plaques.ml

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.geometry.Geometry
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.max
import kotlin.math.min
import kotlin.math.tan

/** Boîte [x, y, largeur, hauteur], comme dans src/segmentation.py. */
data class Boite(val x: Int, val y: Int, val w: Int, val h: Int)

/** Image 8 bits à un canal, en tableau (plus rapide que Mat pour les boucles pixel par pixel). */
class ImageGris(val l: Int, val h: Int, val px: ByteArray) {
    fun blanc(y: Int, x: Int) = px[y * l + x] != 0.toByte()

    fun versMat(): Mat = Mat(h, l, CvType.CV_8UC1).also { it.put(0, 0, px) }

    companion object {
        fun de(m: Mat): ImageGris {
            val c = if (m.isContinuous) m else m.clone()
            val b = ByteArray(c.rows() * c.cols())
            c.get(0, 0, b)
            return ImageGris(c.cols(), c.rows(), b)
        }
    }
}

class Etapes(val couleur: Mat, val sansBords: ImageGris, val fermeture: ImageGris)

class Segmentation(
    val caracteres: List<ByteArray>,          // images 20 x 20 (ordre de lecture)
    val boites: List<Boite>,                  // dans la plaque normalisée (93 px de haut avec la marge)
    val lignes: List<Int>,                    // numéro de ligne de chaque caractère (0 = haut)
    val nbLignes: Int,
    val rejets: List<Pair<Boite, String>>,    // formes écartées et raison
    val etapes: Etapes,
    val source: ImageGris,                    // image d'où sont découpés les caractères
    val texteClair: Boolean,
    var angle: Double = 0.0,
)

/**
 * PHASE 2b : segmentation des caractères par contours. Traduction de src/segmentation.py (fichier figé),
 * avec les options FIGÉES le 25/12/2026 : redresser (cisaillement), bande vide, fusion des cassés ;
 * « recuperer_cadre », « redresser_si_mieux » et « angle_bords » sont désactivées dans la chaîne figée.
 * Version 1.2 (gel v2 du 28/12/2026) : option « bout_rangee » activée (recupererBoutRangee).
 */
object Segmenteur {
    const val MARGE_PLAQUE = 0.08
    private const val HAUTEUR_CAR_MIN = 0.35
    private const val HAUTEUR_CAR_MAX = 0.90
    private const val TAILLE_CAR = 20
    private const val RATIO_MIN = 0.40
    private const val RATIO_MAX = 10.0
    const val BARRE_MAX = 0.12
    private const val HAUTEUR_MIN_LARGE = 0.25
    const val RATIO_2_LIGNES = 2.2
    private const val ANGLE_MIN = 4.0
    private const val BANDE_VIDE_MAX = 0.05

    // ---------------------------------------------------------------- 1. Rognage avec marge
    fun rognerAvecMarge(image: Mat, boite: IntArray, marge: Double = MARGE_PLAQUE): Pair<Mat?, IntArray> {
        val hImg = image.rows()
        val wImg = image.cols()
        val (x1, y1, x2, y2) = boite.toList()
        val mx = marge * (x2 - x1)
        val my = marge * (y2 - y1)
        val nx1 = Py.int(max(0.0, x1 - mx))
        val ny1 = Py.int(max(0.0, y1 - my))
        val nx2 = Py.int(min(wImg.toDouble(), x2 + mx))
        val ny2 = Py.int(min(hImg.toDouble(), y2 + my))
        val coords = intArrayOf(nx1, ny1, nx2, ny2)
        if (nx2 <= nx1 || ny2 <= ny1) return null to coords
        return image.submat(ny1, ny2, nx1, nx2).clone() to coords
    }

    // ---------------------------------------------------------------- 2-3. Binarisation
    private fun renforcerContraste(gris: Mat): Mat {
        val clahe = Imgproc.createCLAHE(2.0, Size(2.0, 8.0))
        return Mat().also { clahe.apply(gris, it) }
    }

    private fun binariserCentre(gris: Mat, texteClair: Boolean, marge: Double): Mat {
        val hh = gris.rows()
        val ww = gris.cols()
        val f = marge / (1 + 2 * marge)
        val centre = gris.submat(Py.int(f * hh), Py.int((1 - f) * hh), Py.int(f * ww), Py.int((1 - f) * ww))
        val tmp = Mat()
        val seuil = Imgproc.threshold(centre, tmp, 0.0, 255.0, Imgproc.THRESH_BINARY + Imgproc.THRESH_OTSU)
        tmp.release()
        val binaire = Mat()
        Imgproc.threshold(gris, binaire, seuil, 255.0, Imgproc.THRESH_BINARY)
        if (!texteClair) Core.bitwise_not(binaire, binaire)
        return binaire
    }

    private fun effacerBords(binaire: Mat): ImageGris {
        val etiquettes = Mat()
        val stats = Mat()
        val centres = Mat()
        val n = Imgproc.connectedComponentsWithStats(binaire, etiquettes, stats, centres, 8)
        val hh = binaire.rows()
        val ww = binaire.cols()
        val st = IntArray(n * 5)
        stats.get(0, 0, st)
        val touche = BooleanArray(n)
        for (k in 1 until n) {
            val x = st[5 * k]; val y = st[5 * k + 1]; val w = st[5 * k + 2]; val h = st[5 * k + 3]
            touche[k] = x == 0 || y == 0 || x + w >= ww || y + h >= hh
        }
        val lab = IntArray(hh * ww)
        etiquettes.get(0, 0, lab)
        val sortie = ImageGris.de(binaire)
        for (i in lab.indices) if (touche[lab[i]]) sortie.px[i] = 0
        etiquettes.release(); stats.release(); centres.release()
        return sortie
    }

    private fun binariserPlaque(plaque: Mat, texteClair: Boolean, marge: Double): Etapes {
        val hauteur = Py.round(Pretraitement.HAUTEUR_PLAQUE * (1 + 2 * marge))
        val couleur = Pretraitement.normaliserHauteur(plaque, hauteur)
        val grisBrut = Mat()
        Imgproc.cvtColor(couleur, grisBrut, Imgproc.COLOR_BGR2GRAY)
        val gris = renforcerContraste(grisBrut)
        grisBrut.release()
        val binaire = binariserCentre(gris, texteClair, marge)
        gris.release()
        val ouv = Pretraitement.ouverture(binaire)
        binaire.release()
        val ferm = Pretraitement.fermeture(ouv)
        ouv.release()
        val sansBords = effacerBords(ferm)
        val fermeture = ImageGris.de(ferm)
        ferm.release()
        return Etapes(couleur, sansBords, fermeture)
    }

    /** Diagnostic (test de parité) : images intermédiaires de la binarisation, pour un sens. */
    fun etapesDiagnostic(plaque: Mat, texteClair: Boolean, marge: Double = MARGE_PLAQUE): Map<String, Mat> {
        val hauteur = Py.round(Pretraitement.HAUTEUR_PLAQUE * (1 + 2 * marge))
        val couleur = Pretraitement.normaliserHauteur(plaque, hauteur)
        val grisBrut = Mat().also { Imgproc.cvtColor(couleur, it, Imgproc.COLOR_BGR2GRAY) }
        val gris = renforcerContraste(grisBrut)
        val binaire = binariserCentre(gris, texteClair, marge)
        val ouv = Pretraitement.ouverture(binaire)
        val ferm = Pretraitement.fermeture(ouv)
        return mapOf("couleur" to couleur, "gris_brut" to grisBrut, "gris" to gris, "binaire" to binaire,
            "ouverture" to ouv, "fermeture" to ferm, "sans_bords" to effacerBords(ferm).versMat())
    }

    // ---------------------------------------------------------------- 4. Une ou deux lignes
    private fun couperEnLignes(img: ImageGris, ratioPlaque: Double): List<IntArray> {
        val hh = img.h
        if (ratioPlaque >= RATIO_2_LIGNES) return listOf(intArrayOf(0, hh))
        val profil = DoubleArray(hh) { y ->
            var n = 0
            for (x in 0 until img.l) if (img.blanc(y, x)) n++
            n.toDouble() / img.l
        }
        val haut = Py.int(0.35 * hh)
        val bas = Py.int(0.65 * hh)
        val yCoupe = haut + Py.argmin(profil, haut, bas)
        val milieu = (Py.int(0.15 * hh) until Py.int(0.85 * hh)).map { profil[it] }
        if (profil[yCoupe] >= 0.5 * Py.median(milieu) + 1e-6) return listOf(intArrayOf(0, hh))
        if (profil[yCoupe] > BANDE_VIDE_MAX) return listOf(intArrayOf(0, hh))     // A2 : vraie bande vide
        return listOf(intArrayOf(0, yCoupe), intArrayOf(yCoupe, hh))
    }

    // ---------------------------------------------------------------- 5-6. Contours et fusions
    fun boitesContours(img: ImageGris): List<Boite> {
        val m = img.versMat()
        val contours = mutableListOf<MatOfPoint>()
        val hierarchie = Mat()
        Imgproc.findContours(m, contours, hierarchie, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
        val boites = contours.map { c -> Geometry.boundingRect(c).let { Boite(it.x, it.y, it.width, it.height) } }
        contours.forEach { it.release() }
        hierarchie.release(); m.release()
        return boites
    }

    private fun fusionnerChevauchements(entree: List<Boite>, seuil: Double = 0.5, empilement: Double = 0.3): List<Boite> {
        val boites = entree.sortedBy { it.x }.toMutableList()
        var fusion = true
        while (fusion) {
            fusion = false
            boucle@ for (i in boites.indices) {
                for (j in i + 1 until boites.size) {
                    val a = boites[i]; val b = boites[j]
                    val recX = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
                    val recY = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
                    if (recX > seuil * min(a.w, b.w) && recY < empilement * min(a.h, b.h)) {
                        val x1 = min(a.x, b.x); val y1 = min(a.y, b.y)
                        val x2 = max(a.x + a.w, b.x + b.w); val y2 = max(a.y + a.h, b.y + b.h)
                        boites[i] = Boite(x1, y1, x2 - x1, y2 - y1)
                        boites.removeAt(j)
                        fusion = true
                        break@boucle
                    }
                }
            }
        }
        return boites
    }

    private fun hauteurReference(boites: List<Boite>, hLigne: Double, hh: Int, ww: Int): Double {
        val candidats = boites.filter { b ->
            b.x > 0 && b.y > 0 && b.x + b.w < ww && b.y + b.h < hh &&
                b.w.toDouble() / b.h in 0.12..2.5 && b.h >= 0.15 * hLigne
        }.map { it.h }.sorted()
        if (candidats.size < 3) return hLigne
        val grands = candidats.subList(candidats.size / 2, candidats.size)
        return min(hLigne, Py.medianInt(grands) / 0.65)
    }

    private fun couperBoitesLarges(boites: List<Boite>, binaire: ImageGris, hLigne: Double): List<Boite> {
        val hautes = boites.filter { it.h >= 0.6 * hLigne && it.w.toDouble() / it.h > 0.35 }
        if (hautes.size < 2) return boites
        val lMed = Py.medianInt(hautes.map { it.w })
        val sortie = mutableListOf<Boite>()
        for (b in boites) {
            val (x, y, w, h) = b
            val k = if (lMed > 0) Py.round(w / lMed) else 1
            if (h < 0.6 * hLigne || w < 1.6 * lMed || k < 2) {
                sortie += b
                continue
            }
            val colonnes = IntArray(w) { c -> (y until y + h).count { binaire.blanc(it, x + c) } }
            val coupes = mutableListOf(0)
            val rayon = max(1, Py.int(0.25 * w / k))
            for (i in 1 until k) {
                val attendu = Py.int((i * w).toDouble() / k)
                val debut = max(0, attendu - rayon)
                val fin = min(w, attendu + rayon + 1)
                if (fin > debut) {
                    val pos = Py.argminInt(colonnes, debut, fin)
                    if (colonnes[debut + pos] <= 0.25 * h) coupes += debut + pos
                }
            }
            coupes += w
            for (m in 0 until coupes.size - 1) {
                val a = coupes[m]; val c = coupes[m + 1]
                if (c - a < 2) continue
                val pleines = (0 until h).filter { r -> (a until c).any { binaire.blanc(y + r, x + it) } }
                if (pleines.isEmpty()) continue
                val y0 = pleines.first(); val y1 = pleines.last() + 1
                sortie += Boite(x + a, y + y0, c - a, y1 - y0)
            }
        }
        return sortie
    }

    private fun fusionnerCasses(entree: List<Boite>, hLigne: Double): List<Boite> {
        val hautes = entree.filter { it.h >= 0.6 * hLigne && it.w.toDouble() / it.h > 0.35 }
        if (hautes.size < 2) return entree
        val lMed = Py.medianInt(hautes.map { it.w })
        val boites = entree.sortedBy { it.x }.toMutableList()
        var i = 0
        while (i < boites.size - 1) {
            val a = boites[i]; val b = boites[i + 1]
            val recX = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
            val x1 = min(a.x, b.x); val y1 = min(a.y, b.y)
            val x2 = max(a.x + a.w, b.x + b.w); val y2 = max(a.y + a.h, b.y + b.h)
            val barre = min(a.w.toDouble() / a.h, b.w.toDouble() / b.h) < BARRE_MAX
            if (!barre && recX > 0.1 * min(a.w, b.w) && min(a.h, b.h) >= 0.4 * hLigne && x2 - x1 <= 1.2 * lMed) {
                boites[i] = Boite(x1, y1, x2 - x1, y2 - y1)
                boites.removeAt(i + 1)
            } else {
                i++
            }
        }
        return boites
    }

    // ---------------------------------------------------------------- 7. Filtres
    private fun masqueBleu(couleur: Mat): ImageGris {
        val hsv = Mat()
        Imgproc.cvtColor(couleur, hsv, Imgproc.COLOR_BGR2HSV)
        val masque = Mat()
        Core.inRange(hsv, Scalar(95.0, 90.0, 40.0), Scalar(135.0, 255.0, 255.0), masque)
        hsv.release()
        return ImageGris.de(masque).also { masque.release() }
    }

    private fun partBleue(bleu: ImageGris, b: Boite): Double {
        var n = 0
        for (y in b.y until b.y + b.h) for (x in b.x until b.x + b.w) if (bleu.blanc(y, x)) n++
        return n.toDouble() / (b.w * b.h)
    }

    private fun raisonRejet(b: Boite, hLigne: Double, hh: Int, ww: Int, bleu: ImageGris): String? {
        val (x, y, w, h) = b
        if (x <= 0 || y <= 0 || x + w >= ww || y + h >= hh) return "touche le bord"
        val hMin = if (w.toDouble() / h >= 0.7) HAUTEUR_MIN_LARGE else HAUTEUR_CAR_MIN
        if (h < hMin * hLigne) return "trop petit"
        if (h > HAUTEUR_CAR_MAX * hLigne) return "trop grand"
        if (w.toDouble() / h < BARRE_MAX) return "barre séparatrice"
        if (h.toDouble() / w < RATIO_MIN) return "trop large"
        if (h.toDouble() / w > RATIO_MAX) return "trop fin"
        if (x < 0.25 * ww && partBleue(bleu, b) > 0.3) return "bande bleue"
        return null
    }

    // ---------------------------------------------------------------- 9. Caractère -> 20 x 20
    fun normaliserCaractere(source: ImageGris, b: Boite): ByteArray {
        val (x, y, w, h) = b
        val cote = Py.int(max(h, w) * 1.15) + 2
        val carre = ByteArray(cote * cote)
        val y0 = (cote - h) / 2
        val x0 = (cote - w) / 2
        for (r in 0 until h) for (c in 0 until w) carre[(y0 + r) * cote + x0 + c] = source.px[(y + r) * source.l + x + c]
        val m = Mat(cote, cote, CvType.CV_8UC1).also { it.put(0, 0, carre) }
        val petit = Mat()
        Imgproc.resize(m, petit, Size(TAILLE_CAR.toDouble(), TAILLE_CAR.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val sortie = ByteArray(TAILLE_CAR * TAILLE_CAR)
        petit.get(0, 0, sortie)
        m.release(); petit.release()
        return sortie
    }

    // ---------------------------------------------------------------- Fonction principale
    private fun segmenterUnSens(plaque: Mat, texteClair: Boolean, marge: Double): Segmentation {
        val etapes = binariserPlaque(plaque, texteClair, marge)
        val propre = etapes.sansBords
        val hh = propre.h
        val ww = propre.l
        val bleu = masqueBleu(etapes.couleur)
        val lignes = couperEnLignes(propre, ww.toDouble() / hh)

        val gardees = mutableListOf<Pair<Int, Boite>>()
        val rejets = mutableListOf<Pair<Boite, String>>()
        for ((num, l) in lignes.withIndex()) {
            val (ya, yb) = l.toList()
            val bande = ImageGris(ww, hh, ByteArray(ww * hh))
            System.arraycopy(propre.px, ya * ww, bande.px, ya * ww, (yb - ya) * ww)
            var hLigne = if (lignes.size == 1) (yb - ya) / (1 + 2 * marge) else (yb - ya).toDouble()
            var boites = fusionnerChevauchements(boitesContours(bande))
            hLigne = hauteurReference(boites, hLigne, hh, ww)
            boites = couperBoitesLarges(boites, propre, hLigne)
            boites = fusionnerCasses(boites, hLigne)                       // option « fusion_casses » (figée : oui)
            for (b in boites) {
                val r = raisonRejet(b, hLigne, hh, ww, bleu)
                if (r == null) gardees += num to b else rejets += b to r
            }
        }
        var triees = gardees.sortedWith(compareBy({ it.first }, { it.second.x }))
        var source = propre
        if (lignes.size == 1 && triees.size >= 3) {                          // option « bout_rangee » (gel v2 : oui)
            val (ajout, src) = recupererBoutRangee(etapes.fermeture, propre, triees.map { it.second }, rejets, propre)
            if (ajout.isNotEmpty()) {
                triees = (triees + ajout.map { 0 to it }).sortedWith(compareBy({ it.first }, { it.second.x }))
                source = src
            }
        }
        return Segmentation(
            caracteres = triees.map { normaliserCaractere(source, it.second) },
            boites = triees.map { it.second },
            lignes = triees.map { it.first },
            nbLignes = lignes.size,
            rejets = rejets,
            etapes = etapes,
            source = source,
            texteClair = texteClair,
        )
    }

    /**
     * V2 (src/segmentation.recuperer_bout_rangee) : le premier ou le dernier caractère d'une plaque à 1 ligne
     * touche parfois le cadre (le « 6 » de 54598 | أ | 6). On cherche, juste après le dernier caractère et juste
     * avant le premier, dans la bande des autres caractères, un morceau de la taille d'un caractère « plein »
     * (jamais un trait fin, qui pourrait être le bord du cadre). Au plus un de chaque côté.
     */
    private fun recupererBoutRangee(
        fermeture: ImageGris, propre: ImageGris, garde: List<Boite>, rejets: List<Pair<Boite, String>>, source: ImageGris,
    ): Pair<List<Boite>, ImageGris> {
        val hh = propre.h
        val ww = propre.l
        val hMed = Py.medianInt(garde.map { it.h })
        val larges = garde.filter { it.w.toDouble() / it.h > 0.35 }.map { it.w }.ifEmpty { garde.map { it.w } }
        val wMed = Py.medianInt(larges)
        val t0 = max(0, Py.int(Py.medianInt(garde.map { it.y }) - 0.1 * hMed))
        val t1 = min(hh, Py.int(Py.medianInt(garde.map { it.y + it.h }) + 0.1 * hMed) + 1)
        val xs = garde.sortedBy { it.x }
        val ecarts = xs.zipWithNext { a, b -> b.x - (a.x + a.w) }
        val ecartMax = 1.5 * max(2.0, Py.medianInt(ecarts)) + 0.5 * wMed
        // candidats : encre effacée parce qu'elle touchait le bord + taches rejetées « trop grand »
        val cand = ByteArray(ww * hh)
        for (i in cand.indices) if (fermeture.px[i] != 0.toByte() && propre.px[i] == 0.toByte()) cand[i] = 255.toByte()
        for ((b, raison) in rejets) {
            if (raison != "trop grand") continue
            for (y in b.y until b.y + b.h) for (x in b.x until b.x + b.w) {
                val i = y * ww + x
                if (propre.px[i] != 0.toByte()) cand[i] = 255.toByte()   // max(cand, propre) : valeurs 0 ou 255
            }
        }
        val bande = Mat(hh, ww, CvType.CV_8UC1, Scalar(0.0))
        if (t1 > t0) bande.put(t0, 0, cand.copyOfRange(t0 * ww, t1 * ww))
        val etiquettes = Mat()
        val stats = Mat()
        val centres = Mat()
        val n = Imgproc.connectedComponentsWithStats(bande, etiquettes, stats, centres, 8)
        val st = IntArray(n * 5)
        stats.get(0, 0, st)
        val finDernier = xs.last().x + xs.last().w
        val debutPremier = xs.first().x
        val ajout = mutableListOf<Pair<Int, Boite>>()
        for (cote in listOf("droite", "gauche")) {
            var meilleur: Triple<Int, Int, Boite>? = null
            for (k in 1 until n) {
                val x = st[5 * k]; val y = st[5 * k + 1]; val w = st[5 * k + 2]; val h = st[5 * k + 3]; val aire = st[5 * k + 4]
                if (cote == "droite" && !(x >= finDernier - 2 && x - finDernier <= ecartMax)) continue
                if (cote == "gauche" && !(x + w <= debutPremier + 2 && debutPremier - (x + w) <= ecartMax)) continue
                if (!(0.75 * hMed <= h && h <= 1.2 * hMed && 0.35 <= w.toDouble() / h && w.toDouble() / h <= 1.0)) continue
                val remplissage = aire.toDouble() / (w * h)
                if (x <= 0 || x + w >= ww || remplissage < 0.15 || remplissage > 0.85) continue
                val m = meilleur
                if (m == null || aire > m.first || (aire == m.first && k > m.second)) meilleur = Triple(aire, k, Boite(x, y, w, h))
            }
            meilleur?.let { ajout += it.second to it.third }
        }
        if (ajout.isEmpty()) {
            bande.release(); etiquettes.release(); stats.release(); centres.release()
            return emptyList<Boite>() to source
        }
        val lab = IntArray(hh * ww)
        etiquettes.get(0, 0, lab)
        bande.release(); etiquettes.release(); stats.release(); centres.release()
        val sortie = ImageGris(ww, hh, source.px.copyOf())
        for ((k, b) in ajout) for (y in b.y until b.y + b.h) for (x in b.x until b.x + b.w) {
            val i = y * ww + x
            if (lab[i] == k) sortie.px[i] = 255.toByte()
        }
        return ajout.map { it.second } to sortie
    }

    private fun score(s: Segmentation): Double {
        val hs = s.boites.map { it.h.toDouble() }
        if (hs.isEmpty()) return 0.0
        val regularite = 1.0 - min(1.0, Py.std(hs) / (Py.mean(hs) + 1e-6))
        return hs.size + regularite
    }

    private fun meilleurSens(plaque: Mat, marge: Double): Segmentation {
        val fonce = segmenterUnSens(plaque, false, marge)     // texte foncé (le plus courant)
        val clair = segmenterUnSens(plaque, true, marge)      // texte clair
        return if (score(clair) > score(fonce)) clair else fonce
    }

    /** Plaque rognée (avec marge) -> caractères 20 x 20 dans l'ordre de lecture. */
    fun segmenter(plaque: Mat, marge: Double = MARGE_PLAQUE): Segmentation {
        var resultat = meilleurSens(plaque, marge)
        resultat.angle = 0.0
        val angle = estimerAngle(resultat.etapes.sansBords)                  // option « redresser » (figée : oui)
        if (angle != null && abs(angle) >= ANGLE_MIN) {
            val cisaillee = cisailler(plaque, angle)                         // option « cisailler » (figée : oui)
            val redresse = meilleurSens(cisaillee, marge)
            cisaillee.release()
            redresse.angle = angle
            resultat = redresse                                              // « redresser_si_mieux » figée : non
        }
        return resultat
    }

    /** A1 : angle (degrés) de la droite qui passe sous les caractères. */
    private fun estimerAngle(binaire: ImageGris): Double? {
        val hh = binaire.h
        val pts = boitesContours(binaire).filter { b ->
            b.h >= 0.25 * hh && b.h <= 0.9 * hh && b.w.toDouble() / b.h >= 0.1 && b.w.toDouble() / b.h <= 1.5
        }.map { (it.x + it.w / 2.0) to (it.y + it.h).toDouble() }
        if (pts.size < 4) return null
        val xs = pts.map { it.first }.toDoubleArray()
        val ys = pts.map { it.second }.toDoubleArray()
        var (pente, origine) = Py.droite(xs, ys)
        val ecart = xs.indices.map { abs(ys[it] - (pente * xs[it] + origine)) }
        val limite = max(2.0, 2 * Py.median(ecart))
        val garde = xs.indices.filter { ecart[it] <= limite }
        if (garde.size >= 4) {
            pente = Py.droite(garde.map { xs[it] }.toDoubleArray(), garde.map { ys[it] }.toDoubleArray()).first
        }
        return Math.toDegrees(atan(pente))
    }

    /** Cisaillement : chaque colonne monte ou descend, les traits verticaux restent droits. */
    private fun cisailler(image: Mat, angle: Double): Mat {
        val h = image.rows()
        val w = image.cols()
        val pente = tan(Math.toRadians(angle))
        val m = Mat(2, 3, CvType.CV_32F)
        m.put(0, 0, floatArrayOf(1f, 0f, 0f, (-pente).toFloat(), 1f, (pente * w / 2).toFloat()))
        val sortie = Mat()
        Imgproc.warpAffine(image, sortie, m, Size(w.toDouble(), h.toDouble()), Imgproc.INTER_LINEAR, Core.BORDER_REPLICATE)
        m.release()
        return sortie
    }
}
