package ma.emsi.plaques.ml

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp

/** Décision du SVM pour un caractère : les deux formes utilisées par src/classifier.py. */
class DecisionSvm(
    val predite: String,          // SVC.predict() : vote « un contre un » (libsvm)
    val scores: DoubleArray,      // SVC.decision_function() forme « ovr », dans l'ordre de Svm.classes
)

/**
 * SVM RBF FIGÉ (models/caracteres_svm_hog.joblib), relu depuis assets/svm_hog.bin
 * (écrit par mobile/outils/exporter_modeles.py, sans perte : vecteurs en float32 exact, coefficients en float64).
 *
 * Calcul identique à libsvm / scikit-learn (plan NumPy vérifié : mêmes prédictions sur 150 caractères sur 150,
 * écart des scores < 3e-14).
 */
class Svm(fichier: ByteArray) {
    val nClasses: Int
    private val nSv: Int
    private val dim: Int
    private val gamma: Double
    private val nSupport: IntArray
    private val debutClasse: IntArray
    private val vecteurs: FloatArray            // nSv x dim
    private val coef: DoubleArray               // (nClasses - 1) x nSv
    private val intercept: DoubleArray          // une valeur par paire (i < j)
    lateinit var classes: List<String>

    init {
        val b = ByteBuffer.wrap(fichier).order(ByteOrder.LITTLE_ENDIAN)
        val magie = ByteArray(8).also { b.get(it) }
        require(String(magie) == "SVMHOG01") { "fichier SVM inattendu" }
        nClasses = b.int
        nSv = b.int
        dim = b.int
        gamma = b.double
        nSupport = IntArray(nClasses) { b.int }
        vecteurs = FloatArray(nSv * dim) { b.float }
        coef = DoubleArray((nClasses - 1) * nSv) { b.double }
        intercept = DoubleArray(nClasses * (nClasses - 1) / 2) { b.double }
        debutClasse = IntArray(nClasses + 1).also { for (i in 0 until nClasses) it[i + 1] = it[i] + nSupport[i] }
        require(dim == Hog.DIMENSION)
    }

    fun decider(x: FloatArray): DecisionSvm {
        // noyau RBF : exp(-gamma * ||x - v||²), calculé en double comme libsvm
        val noyau = DoubleArray(nSv)
        for (s in 0 until nSv) {
            var somme = 0.0
            val base = s * dim
            for (d in 0 until dim) {
                val e = x[d].toDouble() - vecteurs[base + d].toDouble()
                somme += e * e
            }
            noyau[s] = exp(-gamma * somme)
        }
        // décision de chaque paire (i < j), dans l'ordre de libsvm
        val dec = DoubleArray(intercept.size)
        var p = 0
        for (i in 0 until nClasses) for (j in i + 1 until nClasses) {
            var somme = 0.0
            for (k in debutClasse[i] until debutClasse[i + 1]) somme += coef[(j - 1) * nSv + k] * noyau[k]
            for (k in debutClasse[j] until debutClasse[j + 1]) somme += coef[i * nSv + k] * noyau[k]
            dec[p] = somme + intercept[p]
            p++
        }
        // predict() : vote majoritaire (égalité -> première classe)
        val votesLibsvm = IntArray(nClasses)
        // decision_function « ovr » de scikit-learn : votes + confiances ramenées dans ]-1/3, 1/3[
        val votes = DoubleArray(nClasses)
        val conf = DoubleArray(nClasses)
        p = 0
        for (i in 0 until nClasses) for (j in i + 1 until nClasses) {
            if (dec[p] > 0) votesLibsvm[i]++ else votesLibsvm[j]++
            conf[i] -= -dec[p]
            conf[j] += -dec[p]
            if (dec[p] < 0) votes[j] += 1.0 else votes[i] += 1.0
            p++
        }
        var gagnant = 0
        for (i in 1 until nClasses) if (votesLibsvm[i] > votesLibsvm[gagnant]) gagnant = i
        val scores = DoubleArray(nClasses) { votes[it] + conf[it] / (3 * (abs(conf[it]) + 1)) }
        return DecisionSvm(classes[gagnant], scores)
    }
}
