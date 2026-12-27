package ma.emsi.plaques.ml

/**
 * PHASE 4 : règles de reconstruction du texte (Kotlin pur, testées sur la JVM : app/src/test).
 * Traduction de src/pipeline.py, src/recognition.py et src/features.py (fichiers figés).
 */
object Regles {
    const val TYPE_MAROC = "Maroc normale"
    const val TYPE_WW = "Maroc provisoire (WW)"
    const val TYPE_LATINE = "Latine"

    // features.CLASSES : 0-9, A-Z, 6 lettres arabes codées, barre « | » (CET ordre compte pour les égalités)
    val CHIFFRES = (0..9).map { it.toString() }
    val LETTRES = ('A'..'Z').map { it.toString() }
    val ARABES = listOf("ar_A", "ar_B", "ar_D", "ar_H", "ar_W", "ar_T")
    val CLASSES = CHIFFRES + LETTRES + ARABES + listOf("|")
    val CLASSES_LATINES = CLASSES.filter { estChiffre(it) || (it.length == 1 && it[0].isLetter()) }
    val CLASSES_MAROC = CLASSES.filter { estChiffre(it) || it.startsWith("ar_") || it == "|" }
    val NON_ARABES = CLASSES.filter { !it.startsWith("ar_") }

    val CHIFFRE_VERS_LETTRE = mapOf("0" to "O", "1" to "I", "8" to "B")
    val LETTRE_VERS_CHIFFRE = CHIFFRE_VERS_LETTRE.entries.associate { (k, v) -> v to k }

    /** config.LETTRES_ARABES : code de saisie -> lettre arabe affichée. */
    val LETTRES_ARABES = mapOf("A" to "أ", "B" to "ب", "D" to "د", "H" to "هـ", "W" to "و", "T" to "ط")

    // Réglages FIGÉS de la version 2 marocaine (results/configuration_figee.json)
    const val SEUIL_CONFIANCE_ARABE = 2.5

    private val FORMAT_WW = Regex("""\d{1,6}WW""")

    fun estChiffre(c: String) = c.length == 1 && c[0] in '0'..'9'
    fun estLettreLatine(c: String) = c.length == 1 && c[0].isLetter()

    /** 'ar_B' -> 'B' (code de saisie) ; '7' -> '7' ; '|' -> '|'. */
    fun classeVersTexte(c: String) = if (c.startsWith("ar_")) c.substring(3) else c

    /** Caractères + barres écartées, dans l'ordre de lecture ; une liste par ligne. */
    fun sequenceAvecBarres(classes: List<String>, boites: List<Boite>, lignes: List<Int>, barres: List<Boite>): List<List<String>> {
        data class E(val ligne: Int, val x: Int, val c: String)
        val elements = classes.indices.map { E(lignes[it], boites[it].x, classes[it]) }.toMutableList()
        for (b in barres) {
            if (boites.isEmpty()) continue
            val cy = b.y + b.h / 2.0
            val ecarts = DoubleArray(boites.size) { Math.abs(cy - (boites[it].y + boites[it].h / 2.0)) }
            val k = Py.argmin(ecarts)
            elements += E(lignes[k], b.x, "|")
        }
        val tries = elements.sortedWith(compareBy({ it.ligne }, { it.x }))
        return tries.map { it.ligne }.distinct().sorted().map { num -> tries.filter { it.ligne == num }.map { it.c } }
    }

    /** « chiffres | lettre arabe | chiffres » : lettre arabe qui touche une barre, ou 2 barres séparées par 1-2 caractères. */
    fun estMarocNormale(sequence: List<List<String>>): Boolean {
        for (seq in sequence) {
            for ((i, c) in seq.withIndex()) {
                if (c.startsWith("ar_") && "|" in seq.subList(maxOf(0, i - 1), minOf(seq.size, i + 2))) return true
            }
            val barres = seq.indices.filter { seq[it] == "|" }
            if (barres.zipWithNext().any { (i, j) -> j - i - 1 in 1..2 }) return true
        }
        return false
    }

    /** 1 à 6 chiffres puis deux W (lecture parmi chiffres + lettres latines). */
    fun estWw(latines: List<String>): Boolean {
        val n = latines.size
        if (n < 3 || n > 8 || latines.takeLast(2) != listOf("W", "W")) return false
        return latines.dropLast(2).map { LETTRE_VERS_CHIFFRE[it] ?: it }.all { estChiffre(it) }
    }

    /** Correction 0/O, 1/I, 8/B selon les deux voisins de la même ligne. */
    fun corrigerParPosition(classes: List<String>, lignes: List<Int>): List<String> {
        val sortie = classes.toMutableList()
        val n = classes.size
        for ((i, c) in classes.withIndex()) {
            if (c !in CHIFFRE_VERS_LETTRE && c !in LETTRE_VERS_CHIFFRE) continue
            fun memeLigne(j: Int) = j in 0 until n && lignes[j] == lignes[i]
            val voisins = when {
                memeLigne(i - 1) && memeLigne(i + 1) -> listOf(classes[i - 1], classes[i + 1])
                !memeLigne(i - 1) && memeLigne(i + 1) && memeLigne(i + 2) -> listOf(classes[i + 1], classes[i + 2])
                !memeLigne(i + 1) && memeLigne(i - 1) && memeLigne(i - 2) -> listOf(classes[i - 1], classes[i - 2])
                else -> continue
            }
            if (voisins.all { estChiffre(it) }) sortie[i] = LETTRE_VERS_CHIFFRE[c] ?: c
            else if (voisins.all { estLettreLatine(it) }) sortie[i] = CHIFFRE_VERS_LETTRE[c] ?: c
        }
        return sortie
    }

    /** Assemble « 12345|B|6 » (ou « B|6/12345 » sur 2 lignes) ; un « | » au milieu des chiffres devient « 1 ». */
    fun texteMaroc(classes: List<String>, boites: List<Boite>, lignes: List<Int>, barres: List<Boite>): String {
        val texteLignes = mutableListOf<String>()
        for (brute in sequenceAvecBarres(classes, boites, lignes, barres)) {
            var seq = brute.filterIndexed { i, c -> !(c == "|" && i > 0 && brute[i - 1] == "|") }.toMutableList()
            val posArabe = seq.indices.filter { seq[it].startsWith("ar_") }
            for (i in seq.indices) {
                if (seq[i] != "|" || i == 0 || i == seq.size - 1) continue
                val voisinArabe = posArabe.any { Math.abs(i - it) == 1 }
                if (!voisinArabe && estChiffre(seq[i - 1]) && estChiffre(seq[i + 1])) seq[i] = "1"
            }
            val s = seq
            seq = s.filterIndexed { i, c -> !(c == "|" && (i == 0 || i == s.size - 1)) }.toMutableList()
            texteLignes += seq.joinToString("") { classeVersTexte(it) }
        }
        return texteLignes.filter { it.isNotEmpty() }.joinToString("/")
    }

    /** recognition.codes_vers_affichage : « 12345|B|6 » -> « 12345 | ب | 6 », « 609008WW » -> « 609008 WW ». */
    fun codesVersAffichage(texte: String): String {
        if (FORMAT_WW.matches(texte)) return texte.dropLast(2) + " WW"
        if ('|' !in texte) return texte
        return texte.split("/").joinToString("  /  ") { ligne ->
            ligne.split("|").map { it.trim() }.map { LETTRES_ARABES[it] ?: it }.joinToString(" | ")
        }
    }
}
