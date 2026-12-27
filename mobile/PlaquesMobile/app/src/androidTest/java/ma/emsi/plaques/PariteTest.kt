package ma.emsi.plaques

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import ma.emsi.plaques.ml.Boite
import ma.emsi.plaques.ml.Chaine
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest

/**
 * Test de parité PC <-> téléphone : le lot de VALIDATION (mobile/outils/references_parite.py) passe par le VRAI code
 * de l'application (Chaine.decoder + Lecteur.lireImage). Les lectures sont écrites dans
 * files/parite/resultat_telephone.json, puis comparées au PC par mobile/outils/comparer_parite.py.
 */
@RunWith(AndroidJUnit4::class)
class PariteTest {
    private fun boite(b: Boite) = JSONArray(listOf(b.x, b.y, b.w, b.h))

    @Test
    fun lotDeParite() {
        val instr = InstrumentationRegistry.getInstrumentation()
        val lecteur = Chaine.charger(instr.targetContext)
        val assets = instr.context.assets
        val noms = assets.list("parite")!!.sorted()
        assertTrue("lot de parité vide : lancer mobile/outils/references_parite.py", noms.isNotEmpty())
        val images = JSONArray()
        val durees = mutableListOf<Double>()
        for (nom in noms) {
            val octets = assets.open("parite/$nom").use { it.readBytes() }
            val image = Chaine.decoder(octets)!!
            val res = lecteur.lireImage(image)
            durees += res.dureeTotaleMs
            val plaques = JSONArray()
            for (p in res.plaques) {
                val l = p.lecture
                val seg = l.segmentation
                plaques.put(JSONObject().apply {
                    put("boite", JSONArray(p.detection.boite.toList()))
                    put("boite_avec_marge", JSONArray(p.boiteAvecMarge.toList()))
                    put("boite_320", JSONArray(p.detection.boite320.map { it.toDouble() }))
                    put("confiance", p.detection.confiance.toDouble())
                    put("texte", l.texte)
                    put("affichage", l.affichage)
                    put("type", l.type)
                    put("classes_toutes", JSONArray(l.classesToutes))
                    put("classes", JSONArray(l.classes))
                    put("segmentation", JSONObject().apply {
                        put("boites", JSONArray(seg.boites.map { boite(it) }))
                        put("lignes", JSONArray(seg.lignes))
                        put("nb_lignes", seg.nbLignes)
                        put("texte_clair", seg.texteClair)
                        put("angle", seg.angle)
                        put("rejets", JSONArray(seg.rejets.map { JSONArray(listOf(boite(it.first), it.second)) }))
                    })
                    put("nb_barres", l.nbBarres)
                    put("S2", l.s2)
                    put("S1", l.s1)
                })
                p.plaque.release()
            }
            images.put(JSONObject().apply {
                put("image", nom)
                put("sha256", MessageDigest.getInstance("SHA-256").digest(octets).joinToString("") { "%02x".format(it) })
                put("taille", JSONArray(listOf(image.cols(), image.rows())))
                put("plaques", plaques)
                put("duree_ms", res.dureeTotaleMs)
            })
            image.release()
        }
        val dossier = File(instr.targetContext.filesDir, "parite").apply { mkdirs() }
        val sortie = JSONObject().apply {
            put("appareil", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL} (Android ${android.os.Build.VERSION.RELEASE})")
            put("images", images)
            put("duree_mediane_ms", durees.sorted()[durees.size / 2])
        }
        File(dossier, "resultat_telephone.json").writeText(sortie.toString(1))
    }
}
