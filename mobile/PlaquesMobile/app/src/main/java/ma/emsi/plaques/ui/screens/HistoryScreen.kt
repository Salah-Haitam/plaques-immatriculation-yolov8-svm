package ma.emsi.plaques.ui.screens

import android.graphics.Bitmap
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.DeleteSweep
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.History
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ma.emsi.plaques.ml.Regles
import ma.emsi.plaques.ui.EntreeHistorique
import ma.emsi.plaques.ui.PlaqueHistorique
import ma.emsi.plaques.ui.theme.Bleu
import ma.emsi.plaques.ui.theme.Rouge
import ma.emsi.plaques.ui.theme.Vert
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val FORMAT_DATE = SimpleDateFormat("d MMM yyyy 'à' HH:mm", Locale.FRANCE)

@Composable
fun HistoryScreen(
    entrees: List<EntreeHistorique>,
    image: (String) -> Bitmap?,
    onSupprimer: (Long) -> Unit,
    onToutEffacer: () -> Unit,
    onRetour: () -> Unit,
) {
    var confirmer by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 4.dp)) {
            IconButton(onClick = onRetour) { Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Retour") }
            Column(Modifier.weight(1f)) {
                Text("Historique", style = MaterialTheme.typography.titleLarge)
                Text(
                    if (entrees.size <= 1) "${entrees.size} lecture" else "${entrees.size} lectures",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (entrees.isNotEmpty()) {
                IconButton(onClick = { confirmer = true }) {
                    Icon(Icons.Outlined.DeleteSweep, contentDescription = "Tout effacer", tint = Rouge)
                }
            }
        }
        if (entrees.isEmpty()) {
            Box(Modifier.fillMaxSize().padding(32.dp), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Icon(Icons.Outlined.History, contentDescription = null, tint = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.size(48.dp))
                    Spacer(Modifier.height(12.dp))
                    Text("Aucune lecture pour l'instant", style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(4.dp))
                    Text("Chaque plaque lue apparaîtra ici.", style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
                }
            }
        } else {
            LazyColumn(
                Modifier.fillMaxSize().padding(horizontal = 16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(entrees, key = { it.id }) { e -> Ligne(e, image, onSupprimer) }
                item {
                    Text(
                        "Gardé seulement sur ce téléphone, jamais envoyé. Les ${ma.emsi.plaques.ui.Historique.MAX_ENTREES} " +
                            "dernières lectures sont conservées.",
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(vertical = 12.dp),
                    )
                }
            }
        }
    }
    if (confirmer) {
        AlertDialog(
            onDismissRequest = { confirmer = false },
            title = { Text("Effacer tout l'historique ?") },
            text = {
                Text(if (entrees.size == 1) "Cette lecture et ses images seront supprimées du téléphone."
                else "Les ${entrees.size} lectures et leurs images seront supprimées du téléphone.")
            },
            confirmButton = {
                TextButton(onClick = { confirmer = false; onToutEffacer() }) { Text("Tout effacer", color = Rouge) }
            },
            dismissButton = { TextButton(onClick = { confirmer = false }) { Text("Annuler") } },
        )
    }
}

@Composable
private fun Ligne(e: EntreeHistorique, image: (String) -> Bitmap?, onSupprimer: (Long) -> Unit) {
    var ouvert by remember { mutableStateOf(false) }
    val premiere = e.plaques.firstOrNull()
    Card(shape = MaterialTheme.shapes.large, colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.clickable { ouvert = !ouvert }.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Vignette(premiere?.let { p -> rememberImage(p.fichierPlaque, image) } ?: rememberImage(e.fichierPhoto, image))
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(
                        premiere?.affichage?.ifEmpty { "—" } ?: "Aucune plaque",
                        fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold,
                        fontSize = if ((premiere?.affichage?.length ?: 0) > 12) 17.sp else 20.sp,
                        color = if (premiere == null) Rouge else MaterialTheme.colorScheme.onSurface,
                    )
                    Spacer(Modifier.height(4.dp))
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        premiere?.let { BadgeType(it.type) }
                        if (e.plaques.size > 1) {
                            Spacer(Modifier.width(6.dp))
                            Text("+${e.plaques.size - 1} plaque${if (e.plaques.size > 2) "s" else ""}",
                                style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    Text("${FORMAT_DATE.format(Date(e.date))} · ${e.source}", style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Icon(if (ouvert) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore, contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            AnimatedVisibility(ouvert) {
                Column {
                    Spacer(Modifier.height(12.dp))
                    rememberImage(e.fichierPhoto, image)?.let { photo ->
                        Image(photo, contentDescription = "Photo lue", contentScale = ContentScale.Fit,
                            modifier = Modifier.fillMaxWidth().aspectRatio(photo.width.toFloat() / photo.height)
                                .clip(MaterialTheme.shapes.medium))
                    }
                    e.plaques.forEachIndexed { i, p -> DetailPlaque(i + 1, p, e.plaques.size > 1, image) }
                    Spacer(Modifier.height(10.dp))
                    Text("Lecture en ${e.dureeMs.toInt()} ms sur le téléphone", style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Spacer(Modifier.height(10.dp))
                    OutlinedButton(onClick = { onSupprimer(e.id) }, modifier = Modifier.fillMaxWidth(),
                        shape = MaterialTheme.shapes.medium, border = BorderStroke(1.dp, Rouge.copy(alpha = 0.5f))) {
                        Icon(Icons.Outlined.DeleteOutline, contentDescription = null, tint = Rouge)
                        Spacer(Modifier.width(8.dp))
                        Text("Supprimer cette lecture", color = Rouge)
                    }
                }
            }
        }
    }
}

@Composable
private fun DetailPlaque(numero: Int, p: PlaqueHistorique, plusieurs: Boolean, image: (String) -> Bitmap?) {
    Spacer(Modifier.height(12.dp))
    if (plusieurs) {
        Text("Plaque $numero · confiance ${"%.2f".format(Locale.FRANCE, p.confiance)}", style = MaterialTheme.typography.labelLarge)
        Spacer(Modifier.height(6.dp))
    }
    rememberImage(p.fichierPlaque, image)?.let { bmp ->
        Image(bmp, contentDescription = "Plaque rognée", contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxWidth().aspectRatio(bmp.width.toFloat() / bmp.height).clip(MaterialTheme.shapes.small))
        Spacer(Modifier.height(8.dp))
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(p.affichage.ifEmpty { "—" }, fontFamily = FontFamily.Monospace, fontWeight = FontWeight.Bold, fontSize = 18.sp,
            modifier = Modifier.weight(1f))
        BadgeType(p.type)
        if (!plusieurs) {
            Spacer(Modifier.width(6.dp))
            Text("YOLO ${"%.2f".format(Locale.FRANCE, p.confiance)}", style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun Vignette(img: ImageBitmap?) {
    Box(Modifier.width(110.dp).height(48.dp).clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceVariant),
        contentAlignment = Alignment.Center) {
        if (img != null) Image(img, contentDescription = null, contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize())
    }
}

@Composable
private fun BadgeType(type: String) {
    val couleur: Color = if (type == Regles.TYPE_LATINE) Bleu else Vert
    val nom = if (type == Regles.TYPE_MAROC) "Maroc" else type
    Text(nom, style = MaterialTheme.typography.labelMedium, color = couleur,
        modifier = Modifier.border(BorderStroke(1.dp, couleur.copy(alpha = 0.5f)), RoundedCornerShape(50))
            .background(couleur.copy(alpha = 0.08f), RoundedCornerShape(50)).padding(horizontal = 10.dp, vertical = 2.dp))
}

@Composable
private fun rememberImage(nom: String, image: (String) -> Bitmap?): ImageBitmap? =
    remember(nom) { image(nom)?.asImageBitmap() }
