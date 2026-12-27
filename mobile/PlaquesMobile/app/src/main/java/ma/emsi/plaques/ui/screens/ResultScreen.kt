package ma.emsi.plaques.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.material.icons.outlined.SearchOff
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ma.emsi.plaques.ml.Chaine
import ma.emsi.plaques.ml.Regles
import ma.emsi.plaques.ui.EtatLecture
import ma.emsi.plaques.ui.PlaqueAffichee
import ma.emsi.plaques.ui.ResultatAffiche
import ma.emsi.plaques.ui.gaucheADroite
import ma.emsi.plaques.ui.theme.Bleu
import ma.emsi.plaques.ui.theme.Rouge
import ma.emsi.plaques.ui.theme.Vert
import java.util.Locale

private fun nombre(v: Double, decimales: Int = 2) = String.format(Locale.FRANCE, "%.${decimales}f", v)

@Composable
fun ResultScreen(etat: EtatLecture, onNouvellePhoto: () -> Unit, onRetour: () -> Unit) {
    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 4.dp, vertical = 4.dp)) {
            IconButton(onClick = onRetour) { Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Retour") }
            Column {
                Text("Résultat", style = MaterialTheme.typography.titleLarge)
                val source = when (etat) {
                    is EtatLecture.EnCours -> etat.source
                    is EtatLecture.Resultat -> etat.resultat.source
                    else -> null
                }
                if (source != null) Text(source, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        when (etat) {
            is EtatLecture.EnCours, EtatLecture.Inactif -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    CircularProgressIndicator()
                    Spacer(Modifier.height(16.dp))
                    Text("Lecture en cours…", style = MaterialTheme.typography.titleMedium)
                    Text("Détection, segmentation, reconnaissance", style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            is EtatLecture.Erreur -> Column(Modifier.fillMaxSize().padding(24.dp), verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally) {
                Text(etat.message, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.error, textAlign = TextAlign.Center)
                Spacer(Modifier.height(20.dp))
                Boutons(onNouvellePhoto, onRetour)
            }
            is EtatLecture.Resultat -> Contenu(etat.resultat, onNouvellePhoto, onRetour)
        }
    }
}

@Composable
private fun Boutons(onNouvellePhoto: () -> Unit, onRetour: () -> Unit) {
    Button(onClick = onNouvellePhoto, modifier = Modifier.fillMaxWidth().height(52.dp), shape = MaterialTheme.shapes.medium) {
        Icon(Icons.Outlined.PhotoCamera, contentDescription = null)
        Spacer(Modifier.width(10.dp))
        Text("Nouvelle photo")
    }
    Spacer(Modifier.height(10.dp))
    OutlinedButton(onClick = onRetour, modifier = Modifier.fillMaxWidth().height(52.dp), shape = MaterialTheme.shapes.medium) {
        Text("Accueil")
    }
}

@Composable
private fun Carte(content: @Composable () -> Unit) {
    Card(shape = MaterialTheme.shapes.large, colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp)) { content() }
    }
}

@Composable
private fun Etiquette(texte: String) {
    Text(texte.uppercase(), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        letterSpacing = 0.8.sp)
}

@Composable
private fun Badge(texte: String, couleur: Color) {
    Text(texte, style = MaterialTheme.typography.labelLarge, color = couleur,
        modifier = Modifier.border(BorderStroke(1.dp, couleur.copy(alpha = 0.5f)), RoundedCornerShape(50))
            .background(couleur.copy(alpha = 0.08f), RoundedCornerShape(50)).padding(horizontal = 12.dp, vertical = 4.dp))
}

@Composable
private fun Contenu(r: ResultatAffiche, onNouvellePhoto: () -> Unit, onRetour: () -> Unit) {
    var choisie by remember(r) { mutableIntStateOf(0) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp)) {
        Image(r.photo.asImageBitmap(), contentDescription = "Photo analysée", contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxWidth().aspectRatio(r.photo.width.toFloat() / r.photo.height).clip(MaterialTheme.shapes.large))
        Spacer(Modifier.height(14.dp))
        if (r.plaques.isEmpty()) {
            Carte {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Outlined.SearchOff, contentDescription = null, tint = Rouge)
                    Spacer(Modifier.width(10.dp))
                    Text("Aucune plaque détectée", style = MaterialTheme.typography.titleLarge, color = Rouge)
                }
                Spacer(Modifier.height(8.dp))
                Text("YOLO n'a trouvé aucune boîte de confiance ≥ 0,25 (temps ${nombre(r.dureeTotaleMs, 0)} ms). " +
                    "Rapprochez-vous ou cadrez la plaque plus nettement.",
                    style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        } else {
            if (r.plaques.size > 1) {
                Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    r.plaques.forEachIndexed { i, p ->
                        FilterChip(selected = i == choisie, onClick = { choisie = i },
                            label = { Text("Plaque ${p.numero} · ${nombre(p.confiance.toDouble())}") })
                    }
                }
                Spacer(Modifier.height(10.dp))
            }
            Plaque(r.plaques[choisie], r)
        }
        Spacer(Modifier.height(18.dp))
        Boutons(onNouvellePhoto, onRetour)
        Spacer(Modifier.height(16.dp))
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Plaque(p: PlaqueAffichee, r: ResultatAffiche) {
    val couleurType = if (p.type == Regles.TYPE_LATINE) Bleu else Vert
    val nomType = if (p.type == Regles.TYPE_MAROC) "Maroc" else p.type
    Carte {
        Etiquette("Texte lu")
        Spacer(Modifier.height(8.dp))
        Box(
            Modifier.fillMaxWidth().background(Color.White, RoundedCornerShape(10.dp))
                .border(BorderStroke(2.dp, Color(0xFF1F2A37)), RoundedCornerShape(10.dp)).padding(vertical = 14.dp, horizontal = 10.dp),
            contentAlignment = Alignment.Center,
        ) {
            Text(p.affichage.ifEmpty { "—" }, color = Color(0xFF111827), fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Bold, fontSize = if (p.affichage.length > 12) 24.sp else 32.sp, textAlign = TextAlign.Center)
        }
        Spacer(Modifier.height(12.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Badge(nomType, couleurType)
            Badge("Confiance YOLO ${nombre(p.confiance.toDouble())}", MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Spacer(Modifier.height(10.dp))
        Text("Temps : ${nombre(r.dureeTotaleMs, 0)} ms (dont YOLO ${nombre(r.dureeYoloMs, 0)} ms), sur le téléphone",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        r.noteExemple?.let { note ->
            Spacer(Modifier.height(12.dp))
            Column(
                Modifier.fillMaxWidth().background(Rouge.copy(alpha = 0.08f), RoundedCornerShape(10.dp))
                    .border(BorderStroke(1.dp, Rouge.copy(alpha = 0.45f)), RoundedCornerShape(10.dp)).padding(12.dp),
            ) {
                Text("Texte réel : ${gaucheADroite(note.texteReel)}", color = Rouge, fontWeight = FontWeight.Bold,
                    style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(4.dp))
                Text(note.explication, style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
    Spacer(Modifier.height(12.dp))
    Carte {
        Etiquette("Étapes")
        Spacer(Modifier.height(10.dp))
        Text("1. Plaque rognée dans la photo d'origine (marge 8 %)", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(6.dp))
        Image(p.plaque.asImageBitmap(), contentDescription = "Plaque rognée", contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxWidth().aspectRatio(p.plaque.width.toFloat() / p.plaque.height).clip(MaterialTheme.shapes.small))
        Spacer(Modifier.height(14.dp))
        Text("2. Otsu, ouverture, fermeture, contours", style = MaterialTheme.typography.titleMedium)
        Text("${p.caracteres.size} caractères gardés (vert), ${p.nbRejets} formes écartées (rouge)",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(6.dp))
        Image(p.segmentation.asImageBitmap(), contentDescription = "Segmentation", contentScale = ContentScale.Fit,
            filterQuality = FilterQuality.None,
            modifier = Modifier.fillMaxWidth().aspectRatio(p.segmentation.width.toFloat() / p.segmentation.height).clip(MaterialTheme.shapes.small))
        Spacer(Modifier.height(14.dp))
        Text("3. Caractères 20 × 20, lecture brute du SVM (HOG), avant les règles de position",
            style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(6.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            p.caracteres.forEach { (bmp, lu) ->
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Image(bmp.asImageBitmap(), contentDescription = lu, filterQuality = FilterQuality.None,
                        modifier = Modifier.size(44.dp).clip(RoundedCornerShape(6.dp)))
                    Text(Regles.LETTRES_ARABES[lu]?.takeIf { p.type == Regles.TYPE_MAROC } ?: lu,
                        style = MaterialTheme.typography.labelLarge, fontFamily = FontFamily.Monospace)
                }
            }
        }
        Spacer(Modifier.height(6.dp))
        Text("4. Type de plaque d'après la structure, puis texte final : « ${p.texte} »",
            style = MaterialTheme.typography.titleMedium)
    }
    Spacer(Modifier.height(12.dp))
    DetailsTechniques(p, r)
}

@Composable
private fun DetailsTechniques(p: PlaqueAffichee, r: ResultatAffiche) {
    var ouvert by remember { mutableStateOf(false) }
    Carte {
        Row(Modifier.fillMaxWidth().clickable { ouvert = !ouvert }, verticalAlignment = Alignment.CenterVertically) {
            Text("Détails techniques", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
            Icon(if (ouvert) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore, contentDescription = null)
        }
        AnimatedVisibility(ouvert) {
            Column {
                Spacer(Modifier.height(8.dp))
                HorizontalDivider()
                val lignes = listOf(
                    "Photo" to "${r.largeur} × ${r.hauteur} px",
                    "Plaque (boîte YOLO)" to "${p.largeurPx} × ${p.hauteurPx} px",
                    "Lignes de texte" to "${p.nbLignes}",
                    "Barres « | » trouvées" to "${p.nbBarres}",
                    "Redressement" to if (p.angle == 0.0) "aucun" else "${nombre(p.angle, 1)}° (cisaillement)",
                    "Texte" to if (p.texteClair) "clair sur fond foncé" else "foncé sur fond clair",
                    "Règles marocaines" to listOfNotNull("S1".takeIf { p.s1 }, "S2".takeIf { p.s2 }).joinToString().ifEmpty { "non utilisées" },
                    "Lecture de la plaque" to "${nombre(p.dureeLectureMs, 0)} ms",
                    "Modèles" to "YOLOv8n (ONNX) + SVM RBF sur HOG (324 valeurs)",
                    "Chaîne figée le" to runCatching { Chaine.contrat.getString("chaine_figee_le") }.getOrDefault("—"),
                )
                lignes.forEach { (k, v) ->
                    Row(Modifier.fillMaxWidth().padding(vertical = 5.dp)) {
                        Text(k, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.weight(1f))
                        Text(v, style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.End, modifier = Modifier.weight(1.2f))
                    }
                }
            }
        }
    }
}
