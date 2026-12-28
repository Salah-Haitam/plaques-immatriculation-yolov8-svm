package ma.emsi.plaques.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import ma.emsi.plaques.ml.Chaine
import ma.emsi.plaques.ml.ImageGris
import ma.emsi.plaques.ml.LectureImage
import ma.emsi.plaques.ml.PlaqueLue
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max

/**
 * Affichage seulement : une plaque se lit de gauche à droite, mais l'algorithme bidirectionnel d'Unicode fait passer
 * un chiffre qui suit une lettre arabe dans le sens droite-à-gauche (« 17666 | د | 8 » s'affichait « 17666 | 8 | د »).
 * Une marque LTR (U+200E) au début et après chaque lettre arabe garde l'ordre lu. Le texte lu lui-même n'est pas modifié.
 */
internal fun gaucheADroite(s: String): String =
    if (s.isEmpty()) s else "\u200E" + s.replace(Regex("([\\u0600-\\u06FF])"), "$1\u200E")

/** Ce que l'écran Résultat affiche pour une plaque. */
class PlaqueAffichee(
    val numero: Int,
    val texte: String,
    val affichage: String,
    val type: String,
    val confiance: Float,
    val plaque: Bitmap,                     // plaque rognée avec marge
    val segmentation: Bitmap,               // image binaire : caractères en vert, formes écartées en rouge
    val caracteres: List<Pair<Bitmap, String>>,
    val largeurPx: Int,
    val hauteurPx: Int,
    val nbLignes: Int,
    val nbBarres: Int,
    val nbRejets: Int,
    val angle: Double,
    val texteClair: Boolean,
    val s1: Boolean,
    val s2: Boolean,
    val dureeLectureMs: Double,
)

class ResultatAffiche(
    val photo: Bitmap,                      // photo avec les boîtes
    val plaques: List<PlaqueAffichee>,
    val largeur: Int,
    val hauteur: Int,
    val dureeTotaleMs: Double,
    val dureeYoloMs: Double,
    val source: String,
    val noteExemple: NoteExemple? = null,   // texte réel, pour les exemples de la démo où la lecture échoue
)

/** Texte réel d'un exemple de la démo et raison de l'échec (affichage seulement, la lecture n'en tient pas compte). */
class NoteExemple(val texteReel: String, val explication: String)

/**
 * Exemples où la chaîne figée se trompe volontairement (même lecture que sur le PC) : l'écran Résultat affiche le texte
 * réel, pour qu'on ne prenne pas l'échec pour un défaut de l'application.
 */
val NOTES_EXEMPLES = mapOf(
    "maroc_train_2.jpg" to NoteExemple(
        texteReel = "66859 | ب | 8",
        explication = "Exemple d'échec volontaire : plaque inclinée, barres « | » non trouvées, donc lue comme une " +
            "plaque latine. La chaîne figée du PC donne la même lecture.",
    ),
)

sealed interface EtatLecture {
    data object Inactif : EtatLecture
    data class EnCours(val source: String) : EtatLecture
    class Resultat(val resultat: ResultatAffiche) : EtatLecture
    data class Erreur(val message: String) : EtatLecture
}

class PlaquesViewModel(application: Application) : AndroidViewModel(application) {
    private val _etat = MutableStateFlow<EtatLecture>(EtatLecture.Inactif)
    val etat: StateFlow<EtatLecture> = _etat

    /** Historique des lectures, gardé seulement sur le téléphone (voir Historique). */
    val historique = Historique(application)
    private val _entrees = MutableStateFlow<List<EntreeHistorique>>(emptyList())
    val entrees: StateFlow<List<EntreeHistorique>> = _entrees

    init {
        // Chargement des modèles en arrière-plan dès l'ouverture : la première lecture est plus rapide.
        viewModelScope.launch(Dispatchers.Default) { runCatching { Chaine.charger(getApplication()) } }
        viewModelScope.launch(Dispatchers.IO) { _entrees.value = historique.lire() }
    }

    fun supprimerDeLHistorique(id: Long) {
        viewModelScope.launch(Dispatchers.IO) { _entrees.value = historique.supprimer(id) }
    }

    fun effacerHistorique() {
        viewModelScope.launch(Dispatchers.IO) { _entrees.value = historique.toutEffacer() }
    }

    fun analyserPhoto(uri: Uri, source: String) = analyser(source, null) {
        getApplication<Application>().contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: error("Photo illisible")
    }

    fun analyserExemple(nom: String, legende: String) = analyser(legende, NOTES_EXEMPLES[nom]) {
        getApplication<Application>().assets.open("exemples/$nom").use { it.readBytes() }
    }

    fun reinitialiser() {
        _etat.value = EtatLecture.Inactif
    }

    private fun analyser(source: String, note: NoteExemple?, lireOctets: () -> ByteArray) {
        _etat.value = EtatLecture.EnCours(source)
        viewModelScope.launch {
            val nouvel = withContext(Dispatchers.Default) {
                runCatching {
                    val lecteur = Chaine.charger(getApplication())
                    val image = Chaine.decoder(lireOctets()) ?: error("Image illisible")
                    val lecture = lecteur.lireImage(image)
                    EtatLecture.Resultat(preparer(image, lecture, source, note)).also { image.release() }
                }.getOrElse { EtatLecture.Erreur(it.message ?: "Erreur pendant la lecture") }
            }
            _etat.value = nouvel
            // L'historique est écrit APRÈS l'affichage du résultat : il ne ralentit pas la lecture.
            if (nouvel is EtatLecture.Resultat) {
                withContext(Dispatchers.IO) { runCatching { historique.ajouter(nouvel.resultat) }.getOrNull() }
                    ?.let { _entrees.value = it }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- images à afficher
private fun versBitmap(bgr: Mat): Bitmap {
    val rgba = Mat()
    Imgproc.cvtColor(bgr, rgba, if (bgr.channels() == 1) Imgproc.COLOR_GRAY2RGBA else Imgproc.COLOR_BGR2RGBA)
    val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
    Utils.matToBitmap(rgba, bmp)
    rgba.release()
    return bmp
}

private const val VERT = 0xFF2E9E5B.toInt()
private const val ROUGE = 0xFFD04545.toInt()

private fun preparer(image: Mat, lecture: LectureImage, source: String, note: NoteExemple?): ResultatAffiche {
    // Photo réduite pour l'affichage (2000 px au plus) ; la lecture, elle, a utilisé l'image complète.
    val f = minOf(1.0, 2000.0 / max(image.cols(), image.rows()))
    val petite = Mat()
    if (f < 1.0) Imgproc.resize(image, petite, Size(image.cols() * f, image.rows() * f), 0.0, 0.0, Imgproc.INTER_AREA)
    else image.copyTo(petite)
    val photo = versBitmap(petite).copy(Bitmap.Config.ARGB_8888, true)
    petite.release()
    val canvas = Canvas(photo)
    val trait = max(3f, photo.width / 220f)
    val cadre = Paint().apply { style = Paint.Style.STROKE; strokeWidth = trait; color = VERT; isAntiAlias = true }
    val fondNum = Paint().apply { color = VERT; isAntiAlias = true }
    val num = Paint().apply { color = Color.WHITE; textSize = trait * 6; isAntiAlias = true; isFakeBoldText = true }
    lecture.plaques.forEachIndexed { i, p ->
        val b = p.detection.boite
        val r = RectF((b[0] * f).toFloat(), (b[1] * f).toFloat(), (b[2] * f).toFloat(), (b[3] * f).toFloat())
        canvas.drawRect(r, cadre)
        if (lecture.plaques.size > 1) {
            val t = "${i + 1}"
            val l = num.measureText(t) + trait * 3
            canvas.drawRect(r.left, r.top - num.textSize - trait * 2, r.left + l, r.top, fondNum)
            canvas.drawText(t, r.left + trait * 1.5f, r.top - trait * 1.5f, num)
        }
    }
    return ResultatAffiche(
        photo = photo,
        plaques = lecture.plaques.mapIndexed { i, p -> preparerPlaque(i + 1, p) },
        largeur = image.cols(), hauteur = image.rows(),
        dureeTotaleMs = lecture.dureeTotaleMs, dureeYoloMs = lecture.dureeYoloMs, source = source, noteExemple = note,
    )
}

private fun binaireVersBitmap(img: ImageGris, echelle: Int): Bitmap {
    val pixels = IntArray(img.l * img.h) { if (img.px[it] != 0.toByte()) Color.WHITE else 0xFF1B2028.toInt() }
    val bmp = Bitmap.createBitmap(pixels, img.l, img.h, Bitmap.Config.ARGB_8888)
    return Bitmap.createScaledBitmap(bmp, img.l * echelle, img.h * echelle, false)
}

private fun preparerPlaque(numero: Int, p: PlaqueLue): PlaqueAffichee {
    val l = p.lecture
    val seg = l.segmentation
    val e = 3
    val vue = binaireVersBitmap(seg.source, e).copy(Bitmap.Config.ARGB_8888, true)
    val c = Canvas(vue)
    val rouge = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 2f; color = ROUGE }
    val vert = Paint().apply { style = Paint.Style.STROKE; strokeWidth = 4f; color = VERT }
    for ((b, _) in seg.rejets) c.drawRect((b.x * e).toFloat(), (b.y * e).toFloat(), ((b.x + b.w) * e).toFloat(), ((b.y + b.h) * e).toFloat(), rouge)
    for (b in l.boites) c.drawRect((b.x * e).toFloat(), (b.y * e).toFloat(), ((b.x + b.w) * e).toFloat(), ((b.y + b.h) * e).toFloat(), vert)

    val caracteres = seg.caracteres.mapIndexed { i, octets ->
        val px = IntArray(octets.size) { k -> (octets[k].toInt() and 0xFF).let { v -> Color.rgb(v, v, v) } }
        val bmp = Bitmap.createScaledBitmap(Bitmap.createBitmap(px, 20, 20, Bitmap.Config.ARGB_8888), 80, 80, false)
        bmp to (l.classesToutes.getOrNull(i)?.removePrefix("ar_") ?: "")
    }
    val b = p.detection.boite
    return PlaqueAffichee(
        numero = numero, texte = gaucheADroite(l.texte), affichage = gaucheADroite(l.affichage), type = l.type,
        confiance = p.detection.confiance, plaque = versBitmap(p.plaque), segmentation = vue, caracteres = caracteres,
        largeurPx = b[2] - b[0], hauteurPx = b[3] - b[1], nbLignes = seg.nbLignes, nbBarres = l.nbBarres,
        nbRejets = seg.rejets.size, angle = seg.angle, texteClair = seg.texteClair, s1 = l.s1, s2 = l.s2,
        dureeLectureMs = l.dureeLectureMs,
    )
}
