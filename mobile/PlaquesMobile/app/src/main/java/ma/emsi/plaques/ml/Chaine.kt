package ma.emsi.plaques.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.os.Build
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.nio.ByteBuffer
import kotlin.math.max
import kotlin.math.roundToInt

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
        if (!image.empty()) return image
        image.release()
        return decoderAndroid(octets)
    }

    /** Côté maximal d'une photo décodée par Android (une photo de 50 Mpx ferait 200 Mo en mémoire). */
    private const val COTE_MAX = 4096

    /**
     * Secours, utilisé SEULEMENT quand OpenCV ne sait pas lire l'image : surtout les photos HEIC/HEIF, le format
     * par défaut de l'appareil photo des Samsung. Le décodeur d'Android (API 28+) applique l'orientation EXIF,
     * comme imdecode. Les JPEG et PNG ne passent jamais ici : leur décodage reste identique au PC.
     */
    private fun decoderAndroid(octets: ByteArray): Mat? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return null
        val bmp = runCatching {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(ByteBuffer.wrap(octets))) { d, info, _ ->
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                d.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                val cote = max(info.size.width, info.size.height)
                if (cote > COTE_MAX) {
                    val f = COTE_MAX.toDouble() / cote
                    d.setTargetSize((info.size.width * f).roundToInt(), (info.size.height * f).roundToInt())
                }
            }
        }.getOrNull() ?: return null
        // Photos HDR (10 bits) : décodées en RGBA_F16, que bitmapToMat ne prend pas -> ARGB_8888
        val argb = if (bmp.config == Bitmap.Config.ARGB_8888) bmp else bmp.copy(Bitmap.Config.ARGB_8888, false)
        val rgba = Mat()
        Utils.bitmapToMat(argb, rgba)
        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        rgba.release()
        if (argb !== bmp) argb.recycle()
        bmp.recycle()
        return if (bgr.empty()) null else bgr
    }
}
