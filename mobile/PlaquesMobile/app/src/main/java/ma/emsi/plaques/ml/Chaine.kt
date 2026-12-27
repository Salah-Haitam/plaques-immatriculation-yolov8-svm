package ma.emsi.plaques.ml

import android.content.Context
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.imgcodecs.Imgcodecs

/**
 * La chaîne figée complète, chargée une seule fois (YOLO ONNX + SVM HOG).
 * Utilisée par l'application ET par le test de parité (même code, même décodage).
 */
object Chaine {
    @Volatile private var lecteur: Lecteur? = null
    lateinit var contrat: JSONObject
        private set

    fun charger(context: Context): Lecteur {
        lecteur?.let { return it }
        synchronized(this) {
            lecteur?.let { return it }
            check(OpenCVLoader.initLocal()) { "OpenCV n'a pas pu être chargé" }
            val assets = context.applicationContext.assets
            contrat = JSONObject(assets.open("modele.json").bufferedReader(Charsets.UTF_8).readText())
            val yolo = contrat.getJSONObject("yolo")
            val detecteur = Detecteur(
                assets.open(yolo.getString("fichier")).readBytes(),
                confMin = yolo.getDouble("confiance_min").toFloat(),
                iouNms = yolo.getDouble("iou_nms"),
                maxDet = yolo.getInt("max_det"),
            )
            val infosSvm = contrat.getJSONObject("svm")
            val svm = Svm(assets.open(infosSvm.getString("fichier")).readBytes())
            val classes = infosSvm.getJSONArray("classes")
            svm.classes = List(classes.length()) { classes.getString(it) }
            check(svm.classes.size == svm.nClasses)
            return Lecteur(detecteur, svm).also { lecteur = it }
        }
    }

    /**
     * Octets d'une image (JPEG, PNG) -> image BGR, comme cv2.imdecode(..., cv2.IMREAD_COLOR) sur le PC
     * (même version d'OpenCV ; l'orientation EXIF des photos est appliquée).
     */
    fun decoder(octets: ByteArray): Mat? {
        val tampon = MatOfByte(*octets)
        val image = Imgcodecs.imdecode(tampon, Imgcodecs.IMREAD_COLOR)
        tampon.release()
        return if (image.empty()) null else image
    }
}
