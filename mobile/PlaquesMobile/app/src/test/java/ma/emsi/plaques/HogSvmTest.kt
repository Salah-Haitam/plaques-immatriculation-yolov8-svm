package ma.emsi.plaques

import ma.emsi.plaques.ml.Hog
import ma.emsi.plaques.ml.Svm
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/**
 * HOG et SVM Kotlin contre scikit-image et scikit-learn (fixture : 40 vrais caractères de la validation HF,
 * écrite sur le PC avec la chaîne figée). Le HOG doit être identique au bit près, la classe prédite identique.
 */
class HogSvmTest {
    @Test
    fun hogEtSvmCommeSurLePc() {
        val lignes = javaClass.classLoader!!.getResource("hog_svm_reference.txt")!!.readText().trim().lines()
        val svm = Svm(File("src/main/assets/svm_hog.bin").readBytes())
        svm.classes = lignes[0].split(",")
        var hogIdentiques = 0
        var ecartMax = 0.0
        val n = (lignes.size - 1) / 4
        for (k in 0 until n) {
            val image = lignes[1 + 4 * k].split(" ").map { it.toInt().toByte() }.toByteArray()
            val hogPc = lignes[2 + 4 * k].split(" ").map { java.lang.Float.intBitsToFloat(it.toInt()) }
            val predPc = lignes[3 + 4 * k]
            val scoresPc = lignes[4 + 4 * k].split(" ").map { it.toDouble() }
            val hog = Hog.calculer(image)
            if (hog.toList() == hogPc) hogIdentiques++
            val d = svm.decider(hog)
            assertEquals("caractère $k", predPc, d.predite)
            for (i in scoresPc.indices) ecartMax = maxOf(ecartMax, Math.abs(scoresPc[i] - d.scores[i]))
        }
        println("HOG identiques au bit près : $hogIdentiques / $n ; écart max des scores SVM : $ecartMax")
        assertEquals(n, hogIdentiques)
        assert(ecartMax < 1e-9)
    }
}
