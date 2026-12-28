package ma.emsi.plaques.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.max

/** Une plaque d'une lecture passée : texte affiché (déjà mis de gauche à droite), type, confiance YOLO, image rognée. */
class PlaqueHistorique(val affichage: String, val type: String, val confiance: Float, val fichierPlaque: String)

/** Une lecture passée. */
class EntreeHistorique(
    val id: Long,
    val date: Long,                       // millisecondes depuis 1970
    val source: String,                   // « Photo de l'appareil », « Photo de la galerie », nom d'un exemple
    val fichierPhoto: String,
    val plaques: List<PlaqueHistorique>,
    val dureeMs: Double,
)

/**
 * Historique des lectures, gardé UNIQUEMENT sur le téléphone, dans le dossier privé de l'application
 * (files/historique : index.json et des images réduites). Rien n'est envoyé : l'application n'a pas la permission
 * Internet, et la sauvegarde Android est désactivée (allowBackup = false). L'historique n'a aucun effet sur la lecture.
 */
class Historique(context: Context) {
    private val dossier = File(context.filesDir, "historique").apply { mkdirs() }
    private val index = File(dossier, "index.json")

    @Synchronized
    fun lire(): List<EntreeHistorique> {
        if (!index.exists()) return emptyList()
        return runCatching {
            val tab = JSONArray(index.readText())
            (0 until tab.length()).map { i ->
                val o = tab.getJSONObject(i)
                val ps = o.getJSONArray("plaques")
                EntreeHistorique(
                    id = o.getLong("id"), date = o.getLong("date"), source = o.getString("source"),
                    fichierPhoto = o.getString("photo"), dureeMs = o.optDouble("duree_ms", 0.0),
                    plaques = (0 until ps.length()).map { k ->
                        val p = ps.getJSONObject(k)
                        PlaqueHistorique(p.getString("affichage"), p.getString("type"),
                            p.getDouble("confiance").toFloat(), p.getString("plaque"))
                    },
                )
            }.sortedByDescending { it.date }
        }.getOrDefault(emptyList())
    }

    /** Ajoute une lecture (la plus récente en premier) et retourne la liste à jour. */
    @Synchronized
    fun ajouter(r: ResultatAffiche): List<EntreeHistorique> {
        val id = System.currentTimeMillis()
        val photo = "photo_$id.jpg"
        enregistrer(reduire(r.photo, 900), photo)
        val plaques = r.plaques.map { p ->
            val nom = "plaque_${id}_${p.numero}.jpg"
            enregistrer(reduire(p.plaque, 600), nom)
            PlaqueHistorique(p.affichage, p.type, p.confiance, nom)
        }
        val entrees = (listOf(EntreeHistorique(id, id, r.source, photo, plaques, r.dureeTotaleMs)) + lire())
        entrees.drop(MAX_ENTREES).forEach { supprimerFichiers(it) }
        return ecrire(entrees.take(MAX_ENTREES))
    }

    @Synchronized
    fun supprimer(id: Long): List<EntreeHistorique> {
        val (a, garder) = lire().partition { it.id == id }
        a.forEach { supprimerFichiers(it) }
        return ecrire(garder)
    }

    @Synchronized
    fun toutEffacer(): List<EntreeHistorique> {
        dossier.listFiles()?.forEach { it.delete() }
        return emptyList()
    }

    fun image(nom: String): Bitmap? = File(dossier, nom).takeIf { it.exists() }?.let { BitmapFactory.decodeFile(it.path) }

    private fun ecrire(entrees: List<EntreeHistorique>): List<EntreeHistorique> {
        val tab = JSONArray()
        entrees.forEach { e ->
            val ps = JSONArray()
            e.plaques.forEach { p ->
                ps.put(JSONObject().put("affichage", p.affichage).put("type", p.type)
                    .put("confiance", p.confiance.toDouble()).put("plaque", p.fichierPlaque))
            }
            tab.put(JSONObject().put("id", e.id).put("date", e.date).put("source", e.source)
                .put("photo", e.fichierPhoto).put("duree_ms", e.dureeMs).put("plaques", ps))
        }
        val tmp = File(dossier, "index.json.tmp")
        tmp.writeText(tab.toString())
        tmp.renameTo(index)
        return entrees
    }

    private fun supprimerFichiers(e: EntreeHistorique) {
        File(dossier, e.fichierPhoto).delete()
        e.plaques.forEach { File(dossier, it.fichierPlaque).delete() }
    }

    private fun enregistrer(bmp: Bitmap, nom: String) {
        File(dossier, nom).outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 85, it) }
    }

    /** Image réduite pour l'historique (affichage seulement) : côté le plus long ramené à [cote] px au plus. */
    private fun reduire(bmp: Bitmap, cote: Int): Bitmap {
        val f = cote.toFloat() / max(bmp.width, bmp.height)
        return if (f >= 1f) bmp else Bitmap.createScaledBitmap(bmp, (bmp.width * f).toInt().coerceAtLeast(1),
            (bmp.height * f).toInt().coerceAtLeast(1), true)
    }

    companion object {
        const val MAX_ENTREES = 50
    }
}
