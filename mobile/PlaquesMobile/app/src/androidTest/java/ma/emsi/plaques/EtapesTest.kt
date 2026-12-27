package ma.emsi.plaques

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import ma.emsi.plaques.ml.Chaine
import ma.emsi.plaques.ml.Segmenteur
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.MatOfInt
import org.opencv.imgcodecs.Imgcodecs
import java.io.File

/**
 * Diagnostic de parité : pour quelques images du lot (argument « images »), écrit en PNG (sans perte) la plaque
 * rognée et chaque image intermédiaire de la binarisation, pour les comparer pixel par pixel à celles du PC.
 */
@RunWith(AndroidJUnit4::class)
class EtapesTest {
    @Test
    fun etapes() {
        val instr = InstrumentationRegistry.getInstrumentation()
        val lecteur = Chaine.charger(instr.targetContext)
        val noms = (InstrumentationRegistry.getArguments().getString("images") ?: return).split(",")
        val dossier = File(instr.targetContext.filesDir, "etapes").apply { deleteRecursively(); mkdirs() }
        for (nom in noms) {
            val octets = instr.context.assets.open("parite/$nom").use { it.readBytes() }
            val image = Chaine.decoder(octets)!!
            Imgcodecs.imwrite(File(dossier, "${nom}_image.png").path, image, MatOfInt())
            val res = lecteur.lireImage(image)
            val p = res.plaques.first()
            Imgcodecs.imwrite(File(dossier, "${nom}_plaque.png").path, p.plaque)
            for (sens in listOf(false, true)) {
                for ((etape, m) in Segmenteur.etapesDiagnostic(p.plaque, sens)) {
                    Imgcodecs.imwrite(File(dossier, "${nom}_${if (sens) "clair" else "fonce"}_$etape.png").path, m)
                }
            }
        }
    }
}
