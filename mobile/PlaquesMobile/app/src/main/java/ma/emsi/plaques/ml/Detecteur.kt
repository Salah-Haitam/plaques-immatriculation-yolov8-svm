package ma.emsi.plaques.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.opencv.core.Mat
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

/** Une plaque trouvée par YOLO. */
class PlaqueDetectee(
    val boite320: FloatArray,      // x1, y1, x2, y2 dans l'image 320 x 320
    val boite: IntArray,           // x1, y1, x2, y2 dans l'image ORIGINALE
    val confiance: Float,
)

class Detection(val plaques: List<PlaqueDetectee>, val infos: Pretraitement.Infos, val dureeYoloMs: Double)

/**
 * PHASE 2a : détection de la plaque. Traduction de src/detection.py (detecter_plaques).
 *
 * Le modèle est le YOLOv8n FIGÉ (models/yolo_plaques.pt) exporté en ONNX sans changer ses poids.
 * Le post-traitement reproduit celui de predict() d'Ultralytics 8.4 (réglages par défaut, lus dans Ultralytics et
 * écrits dans modele.json) : score > 0,25, tri stable par score décroissant, NMS glouton (une boîte est supprimée si
 * son IoU, calculé en double, dépasse 0,5), au plus 1000 boîtes, ramenées dans [0, 320].
 * Vérifié sur le PC : mêmes boîtes que PyTorch sur toute la validation YOLO (mobile/outils/exporter_modeles.py).
 */
class Detecteur(
    modeleOnnx: ByteArray,
    private val confMin: Float,
    private val iouNms: Double,
    private val maxDet: Int,
) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(modeleOnnx, OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(4)
    })
    private val nomEntree = session.inputNames.first()
    private val taille = Pretraitement.IMG_SIZE

    fun detecter(imageBgr: Mat): Detection {
        val (image320, infos) = Pretraitement.redimensionner320(imageBgr)
        val entree = tenseur(image320)
        image320.release()
        val debut = System.nanoTime()
        val sortie: FloatArray
        val nAncres: Int
        OnnxTensor.createTensor(env, entree, longArrayOf(1, 3, taille.toLong(), taille.toLong())).use { t ->
            session.run(mapOf(nomEntree to t)).use { r ->
                val tenseur = r.get(0) as OnnxTensor
                nAncres = tenseur.info.shape[2].toInt()                   // 2100 pour 320 x 320
                val fb = tenseur.floatBuffer
                sortie = FloatArray(fb.remaining()).also { fb.get(it) }
            }
        }
        val duree = (System.nanoTime() - debut) / 1e6

        val plaques = mutableListOf<PlaqueDetectee>()
        for (b in nms(sortie, nAncres)) {
            val boite = Pretraitement.boiteVersOriginale(b.first, infos, imageBgr.rows(), imageBgr.cols())
            if (boite[2] - boite[0] < 2 || boite[3] - boite[1] < 2) continue
            plaques += PlaqueDetectee(b.first, boite, b.second)
        }
        // la plus sûre en premier (tri stable, comme sorted() de Python)
        return Detection(plaques.sortedByDescending { it.confiance }, infos, duree)
    }

    /** 320 x 320 BGR uint8 -> 1 x 3 x 320 x 320 RGB float32 / 255. */
    private fun tenseur(image320: Mat): FloatBuffer {
        val n = taille * taille
        val octets = ByteArray(n * 3)
        image320.get(0, 0, octets)
        val fb = FloatBuffer.allocate(3 * n)
        val tab = fb.array()
        for (i in 0 until n) {
            val b = octets[3 * i].toInt() and 0xFF
            val g = octets[3 * i + 1].toInt() and 0xFF
            val r = octets[3 * i + 2].toInt() and 0xFF
            tab[i] = r.toFloat() / 255f
            tab[n + i] = g.toFloat() / 255f
            tab[2 * n + i] = b.toFloat() / 255f
        }
        return fb
    }

    /** Sortie (1, 5, N) : cx, cy, w, h, score. Retourne les boîtes gardées (xyxy 320) et leur score. */
    private fun nms(p: FloatArray, n: Int): List<Pair<FloatArray, Float>> {
        val candidats = (0 until n).filter { p[4 * n + it] > confMin }
            .sortedByDescending { p[4 * n + it] }
        val boites = candidats.map { k ->
            val cx = p[k]; val cy = p[n + k]; val w = p[2 * n + k] / 2f; val h = p[3 * n + k] / 2f
            floatArrayOf(cx - w, cy - h, cx + w, cy + h)
        }
        val gardees = mutableListOf<Int>()
        for (i in boites.indices) {
            val b = boites[i].map { it.toDouble() }
            val supprimee = gardees.any { j ->
                val a = boites[j].map { it.toDouble() }
                val inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                val union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                union > 0.0 && inter / union > iouNms
            }
            if (!supprimee) gardees += i
            if (gardees.size == maxDet) break
        }
        val t = taille.toFloat()
        return gardees.map { i ->
            val b = boites[i]
            floatArrayOf(b[0].coerceIn(0f, t), b[1].coerceIn(0f, t), b[2].coerceIn(0f, t), b[3].coerceIn(0f, t)) to
                p[4 * n + candidats[i]]
        }
    }

    override fun close() {
        session.close()
    }
}
