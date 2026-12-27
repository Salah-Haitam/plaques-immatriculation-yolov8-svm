package ma.emsi.plaques

import ma.emsi.plaques.ml.Boite
import ma.emsi.plaques.ml.Regles
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Exemples des docstrings de src/pipeline.py et src/recognition.py (fichiers figés). */
class ReglesTest {
    @Test
    fun affichage() {
        assertEquals("12345 | ب | 6", Regles.codesVersAffichage("12345|B|6"))
        assertEquals("ب | 6  /  12345", Regles.codesVersAffichage("B|6/12345"))
        assertEquals("AL652AE", Regles.codesVersAffichage("AL652AE"))
        assertEquals("609008 WW", Regles.codesVersAffichage("609008WW"))
    }

    @Test
    fun correctionParPosition() {
        // Valeur réelle de src/pipeline.corriger_par_position sur « 51G1O209 » : « 51GI0209 ».
        // (La docstring annonce « 51G10209 », mais le « 1 » est entouré de G et de O, deux lettres : il devient « I ».)
        val c = "51G1O209".map { it.toString() }
        assertEquals("51GI0209", Regles.corrigerParPosition(c, List(c.size) { 0 }).joinToString(""))
    }

    @Test
    fun ww() {
        assertTrue(Regles.estWw("609008WW".map { it.toString() }))
        assertTrue(Regles.estWw("6O9008WW".map { it.toString() }))     // O -> 0
        assertFalse(Regles.estWw("AB9008WW".map { it.toString() }))
        assertFalse(Regles.estWw("WW".map { it.toString() }))
    }

    @Test
    fun marocNormale() {
        assertTrue(Regles.estMarocNormale(listOf(listOf("1", "2", "|", "ar_B", "|", "6"))))
        assertTrue(Regles.estMarocNormale(listOf(listOf("1", "2", "|", "7", "|", "6"))))   // 2 barres autour d'un caractère
        assertFalse(Regles.estMarocNormale(listOf(listOf("1", "ar_A", "2", "3"))))          // lettre arabe sans barre
    }

    @Test
    fun texteMarocBarreDevenueUn() {
        // valeur de src/pipeline._texte_maroc : la barre entre 2 et 3 (loin de la lettre) devient « 1 »
        val classes = listOf("1", "2", "3", "ar_B", "6")
        val boites = listOf(0, 10, 20, 40, 60).map { Boite(it, 5, 8, 20) }
        val barres = listOf(Boite(15, 5, 2, 20), Boite(32, 5, 2, 20), Boite(52, 5, 2, 20))
        assertEquals("1213|B|6", Regles.texteMaroc(classes, boites, List(5) { 0 }, barres))
    }
}
