package ma.emsi.plaques.ml

import org.opencv.core.Mat
import kotlin.math.max
import kotlin.math.min

/** Lecture d'une plaque : texte, type et toutes les étapes (pour l'affichage). */
class LecturePlaque(
    val texte: String,
    val affichage: String,
    val type: String,
    val classesToutes: List<String>,       // lecture avec toutes les classes
    val classes: List<String>,             // lecture finale
    val boites: List<Boite>,               // boîtes finales (S2 peut recouper « WW »)
    val segmentation: Segmentation,
    val nbBarres: Int,
    val s1: Boolean,
    val s2: Boolean,
    val dureeLectureMs: Double,
)

class PlaqueLue(
    val detection: PlaqueDetectee,
    val boiteAvecMarge: IntArray,
    val plaque: Mat,                       // plaque rognée avec marge (BGR)
    val lecture: LecturePlaque,
)

class LectureImage(val plaques: List<PlaqueLue>, val dureeYoloMs: Double, val dureeTotaleMs: Double)

/**
 * PHASE 3 + 4 : caractères -> SVM + HOG -> type de plaque -> texte. Traduction de src/pipeline.py
 * (lire_plaque, lire_image) avec les options FIGÉES : S1 (seuil 2,5) et S2 activées, S1-bis désactivée.
 */
class Lecteur(private val detecteur: Detecteur, private val svm: Svm) {
    private val indexClasse: Map<String, Int> = svm.classes.withIndex().associate { (i, c) -> c to i }

    private fun decisions(images: List<ByteArray>) = images.map { svm.decider(Hog.calculer(it)) }

    /** classifier.predire(..., classes_autorisees) : meilleure classe PARMI les classes autorisées. */
    private fun meilleure(d: DecisionSvm, autorisees: List<String>): String {
        val idx = autorisees.mapNotNull { indexClasse[it] }
        var k = 0
        for (t in 1 until idx.size) if (d.scores[idx[t]] > d.scores[idx[k]]) k = t
        return svm.classes[idx[k]]
    }

    /** Confiance « lettre arabe » : meilleur score arabe moins meilleur score des autres classes. */
    private fun ecartArabe(d: DecisionSvm): Double {
        val a = Regles.ARABES.mapNotNull { indexClasse[it] }.maxOf { d.scores[it] }
        val b = Regles.NON_ARABES.mapNotNull { indexClasse[it] }.maxOf { d.scores[it] }
        return a - b
    }

    /** S1 : structure « 1-5 chiffres + lettre arabe + 1-2 chiffres » sans barre. */
    private fun structureMaroc(ds: List<DecisionSvm>, lignes: List<Int>): List<String>? {
        val n = lignes.size
        if (n < 3 || lignes.toSet().size != 1) return null
        val ecarts = ds.map { ecartArabe(it) }
        var meilleur: Triple<Double, Int, List<String>>? = null
        for (p in 1 until n - 1) {
            if (ecarts[p] < Regles.SEUIL_CONFIANCE_ARABE) continue
            val lu = (0 until n).map { i ->
                meilleure(ds[i], when {
                    i == p -> Regles.ARABES
                    Math.abs(i - p) == 1 -> Regles.CHIFFRES + "|"
                    else -> Regles.CHIFFRES
                })
            }
            val gauche = lu.subList(0, p).count { it != "|" }
            val droite = lu.subList(p + 1, n).count { it != "|" }
            if (gauche in 1..5 && droite in 1..2 && (meilleur == null || ecarts[p] > meilleur.first)) {
                meilleur = Triple(ecarts[p], p, lu)
            }
        }
        return meilleur?.third
    }

    /** S2 : « WW » collé coupé en 3-4 morceaux -> recoupé en deux à la colonne la moins blanche. */
    private fun relireWw(seg: Segmentation, ds: List<DecisionSvm>, latines: List<String>, boites: List<Boite>,
                         lignes: List<Int>): Triple<List<String>, List<Boite>, List<Int>>? {
        val n = latines.size
        if (n < 4 || lignes.toSet().size != 1) return null
        val source = seg.source
        val hMed = Py.medianInt(boites.map { it.h })
        for (k in min(6, n - 2) downTo 1) {
            val debut = latines.subList(0, k).map { Regles.LETTRE_VERS_CHIFFRE[it] ?: it }
            if (debut.count { !Regles.estChiffre(it) } > 1) continue
            val ecartsDebut = (0 until k - 1).map { boites[it + 1].x - (boites[it].x + boites[it].w) }
            val espace = boites[k].x - (boites[k - 1].x + boites[k - 1].w)
            if (espace < 0.5 * hMed || espace < 2 * (ecartsDebut.maxOrNull() ?: 0)) continue
            val fin = boites.subList(k, boites.size)
            if (fin.zipWithNext().any { (b1, b2) -> b2.x - (b1.x + b1.w) > 0.5 * hMed }) continue
            val x0 = fin.minOf { it.x }; val y0 = fin.minOf { it.y }
            val x1 = fin.maxOf { it.x + it.w }; val y1 = fin.maxOf { it.y + it.h }
            val rapport = (x1 - x0).toDouble() / max(1, y1 - y0)
            if (rapport < 1.0 || rapport > 4.0) continue
            val w = x1 - x0
            val a = Py.int(0.35 * w)
            val b = max(Py.int(0.65 * w), a + 1)
            val colonnes = IntArray(b - a) { c -> (y0 until y1).count { source.blanc(it, x0 + a + c) } }
            val coupe = a + Py.argminInt(colonnes, 0, colonnes.size)
            val moities = listOf(Boite(x0, y0, coupe, y1 - y0), Boite(x0 + coupe, y0, w - coupe, y1 - y0))
            val dMoities = decisions(moities.map { Segmenteur.normaliserCaractere(source, it) })
            if (dMoities.map { meilleure(it, Regles.CLASSES_LATINES) } == listOf("W", "W")) {
                val chiffres = ds.subList(0, k).map { meilleure(it, Regles.CHIFFRES) }
                return Triple(chiffres + listOf("W", "W"), boites.subList(0, k) + moities, List(k + 2) { lignes[0] })
            }
        }
        return null
    }

    fun lirePlaque(plaque: Mat): LecturePlaque {
        val debut = System.nanoTime()
        val seg = Segmenteur.segmenter(plaque)
        var boites = seg.boites
        var lignes = seg.lignes
        val barres = seg.rejets.filter { it.second == "barre séparatrice" }.map { it.first }
        val ds = decisions(seg.caracteres)
        val toutes = ds.map { it.predite }
        var s1 = false
        var s2 = false
        var type: String
        var finales: List<String>
        if (Regles.estMarocNormale(Regles.sequenceAvecBarres(toutes, boites, lignes, barres))) {
            type = Regles.TYPE_MAROC
            finales = ds.map { meilleure(it, Regles.CLASSES_MAROC) }
        } else {
            finales = ds.map { meilleure(it, Regles.CLASSES_LATINES) }
            type = if (Regles.estWw(finales)) Regles.TYPE_WW else Regles.TYPE_LATINE
            if (type == Regles.TYPE_LATINE && ds.isNotEmpty()) {
                relireWw(seg, ds, finales, boites, lignes)?.let { (c, b, l) ->
                    type = Regles.TYPE_WW; finales = c; boites = b; lignes = l; s2 = true
                }
            }
            if (type == Regles.TYPE_LATINE && ds.isNotEmpty()) {
                structureMaroc(ds, lignes)?.let { type = Regles.TYPE_MAROC; finales = it; s1 = true }
            }
        }
        if (type != Regles.TYPE_MAROC) finales = Regles.corrigerParPosition(finales, lignes)
        if (type == Regles.TYPE_WW) {
            finales = finales.dropLast(2).map { Regles.LETTRE_VERS_CHIFFRE[it] ?: it } + listOf("W", "W")
        }
        val texte = if (type == Regles.TYPE_MAROC) Regles.texteMaroc(finales, boites, lignes, barres) else finales.joinToString("")
        return LecturePlaque(
            texte = texte,
            affichage = if (type != Regles.TYPE_LATINE) Regles.codesVersAffichage(texte) else texte,
            type = type, classesToutes = toutes, classes = finales, boites = boites, segmentation = seg,
            nbBarres = barres.size, s1 = s1, s2 = s2, dureeLectureMs = (System.nanoTime() - debut) / 1e6,
        )
    }

    /** Image originale (BGR) -> toutes les plaques lues, la plus sûre en premier. */
    fun lireImage(image: Mat): LectureImage {
        val debut = System.nanoTime()
        val det = detecteur.detecter(image)
        val plaques = det.plaques.mapNotNull { p ->
            val (plaque, marge) = Segmenteur.rognerAvecMarge(image, p.boite)
            plaque?.let { PlaqueLue(p, marge, it, lirePlaque(it)) }
        }
        return LectureImage(plaques, det.dureeYoloMs, (System.nanoTime() - debut) / 1e6)
    }
}
