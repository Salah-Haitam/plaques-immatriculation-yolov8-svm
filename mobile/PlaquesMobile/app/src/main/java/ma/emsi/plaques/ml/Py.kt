package ma.emsi.plaques.ml

/**
 * Petites fonctions qui reproduisent EXACTEMENT le comportement de Python / NumPy
 * utilisé par la chaîne figée (src/). Sans elles, un arrondi différent suffirait
 * à décaler une boîte d'un pixel.
 */
internal object Py {
    /** round() de Python 3 : arrondi au pair le plus proche (round(2.5) = 2, round(3.5) = 4). */
    fun round(x: Double): Int = Math.rint(x).toInt()

    /** int() de Python sur un flottant : troncature vers zéro. */
    fun int(x: Double): Int = x.toInt()

    /** np.median : moyenne des deux valeurs du milieu si le nombre est pair. */
    fun median(valeurs: List<Double>): Double {
        require(valeurs.isNotEmpty())
        val v = valeurs.sorted()
        val n = v.size
        return if (n % 2 == 1) v[n / 2] else (v[n / 2 - 1] + v[n / 2]) / 2.0
    }

    fun medianInt(valeurs: List<Int>): Double = median(valeurs.map { it.toDouble() })

    /** np.mean */
    fun mean(valeurs: List<Double>): Double = valeurs.sum() / valeurs.size

    /** np.std (écart-type de population, ddof = 0). */
    fun std(valeurs: List<Double>): Double {
        val m = mean(valeurs)
        return Math.sqrt(valeurs.sumOf { (it - m) * (it - m) } / valeurs.size)
    }

    /** np.argmin : position du PREMIER minimum. */
    fun argmin(v: DoubleArray, debut: Int = 0, fin: Int = v.size): Int {
        var k = debut
        for (i in debut + 1 until fin) if (v[i] < v[k]) k = i
        return k - debut
    }

    fun argminInt(v: IntArray, debut: Int, fin: Int): Int {
        var k = debut
        for (i in debut + 1 until fin) if (v[i] < v[k]) k = i
        return k - debut
    }

    /** np.argmax : position du PREMIER maximum. */
    fun argmax(v: DoubleArray): Int {
        var k = 0
        for (i in 1 until v.size) if (v[i] > v[k]) k = i
        return k
    }

    /** Opérateur % de NumPy sur des flottants (résultat du signe du diviseur). */
    fun mod(a: Double, b: Double): Double {
        var m = a % b
        if (m != 0.0) {
            if ((b < 0) != (m < 0)) m += b
        } else {
            m = Math.copySign(0.0, b)
        }
        return m
    }

    /** np.polyfit(x, y, 1) : (pente, origine) par moindres carrés. */
    fun droite(xs: DoubleArray, ys: DoubleArray): Pair<Double, Double> {
        val mx = xs.average()
        val my = ys.average()
        var sxy = 0.0
        var sxx = 0.0
        for (i in xs.indices) {
            sxy += (xs[i] - mx) * (ys[i] - my)
            sxx += (xs[i] - mx) * (xs[i] - mx)
        }
        val pente = sxy / sxx
        return pente to (my - pente * mx)
    }
}
