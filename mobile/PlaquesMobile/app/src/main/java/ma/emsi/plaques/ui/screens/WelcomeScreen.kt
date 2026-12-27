package ma.emsi.plaques.ui.screens

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.LinearOutSlowInEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowForward
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import ma.emsi.plaques.ui.theme.Rouge
import ma.emsi.plaques.ui.theme.Vert
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Écran de bienvenue. Une animation en boucle résume la chaîne du projet :
 * la voiture arrive, YOLOv8 encadre la plaque (photo), la plaque est rognée puis découpée en caractères (OpenCV),
 * chaque caractère est lu (SVM) et le texte de la plaque se reconstruit ; puis la voiture repart.
 * Le bouton « Commencer » mène à l'écran d'accueil (photo, galerie, exemples).
 */
@Composable
fun WelcomeScreen(onCommencer: () -> Unit) {
    val apparition = remember { Animatable(0f) }   // titre et bouton
    LaunchedEffect(Unit) { apparition.animateTo(1f, tween(900, delayMillis = 500, easing = LinearOutSlowInEasing)) }

    val couleurs = MaterialTheme.colorScheme
    Box(
        Modifier.fillMaxSize()
            .background(Brush.verticalGradient(listOf(couleurs.primaryContainer, couleurs.background, couleurs.background))),
    ) {
        Column(
            Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState())
                .padding(horizontal = 24.dp, vertical = 20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            Column(
                Modifier.graphicsLayer {
                    alpha = apparition.value
                    translationY = (1f - apparition.value) * -20.dp.toPx()
                },
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text("Bienvenue sur", style = MaterialTheme.typography.titleMedium, color = couleurs.onSurfaceVariant)
                Text(
                    "PlaqueScan", style = MaterialTheme.typography.displaySmall, fontWeight = FontWeight.Bold,
                    color = couleurs.primary,
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    "Une photo suffit : la plaque est trouvée et lue sur le téléphone, sans connexion.",
                    style = MaterialTheme.typography.bodyLarge, color = couleurs.onSurfaceVariant,
                    textAlign = TextAlign.Center,
                )
            }

            Spacer(Modifier.height(16.dp))
            ScenePresentation(Modifier.fillMaxWidth().widthIn(max = 380.dp))
            Spacer(Modifier.height(18.dp))

            Button(
                onClick = onCommencer,
                modifier = Modifier.fillMaxWidth().widthIn(max = 380.dp).height(56.dp).graphicsLayer {
                    alpha = apparition.value
                    translationY = (1f - apparition.value) * 20.dp.toPx()
                },
                enabled = apparition.value > 0.3f,
                shape = MaterialTheme.shapes.medium,
            ) {
                Text("Commencer", style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.width(10.dp))
                Icon(Icons.AutoMirrored.Filled.ArrowForward, contentDescription = null)
            }

            Spacer(Modifier.height(18.dp))
            Text(
                "Projet de Vision Artificielle · EMSI · 2026-2027",
                style = MaterialTheme.typography.bodySmall, color = couleurs.onSurfaceVariant,
                textAlign = TextAlign.Center, modifier = Modifier.graphicsLayer { alpha = apparition.value },
            )
        }
    }
}

// ------------------------------------------------------------------------------------------- scénario de l'animation
// Temps en millisecondes dans un cycle ; la scène est dessinée sur une grille de 200 x 178 unités.
private const val CYCLE = 9600f
private const val ARRIVEE = 1400f         // la voiture s'arrête
private const val VISEUR = 2300f          // le cadre de détection est sur la plaque
private const val FLASH = 2550f           // photo prise
private const val ROGNAGE = 3400f         // la plaque est agrandie sous la voiture
private const val SEGMENTATION = 4900f    // tous les caractères sont encadrés
private const val LECTURE = 6300f         // la ligne de lecture a traversé la plaque
private const val DEPART = 8300f          // la voiture repart
private const val HAUTEUR = 178f

private class Jeton(val texte: String, val x: Float, val caractere: Boolean)

/** Plaque marocaine d'exemple, 12345 | ب | 6 (même exemple que le README), écrite de gauche à droite. */
private val JETONS = listOf(
    Jeton("1", 52f, true), Jeton("2", 64f, true), Jeton("3", 76f, true), Jeton("4", 88f, true), Jeton("5", 100f, true),
    Jeton("|", 111f, false), Jeton("ب", 123f, true), Jeton("|", 135f, false), Jeton("6", 147f, true),
)
private val PETITE_PLAQUE = floatArrayOf(14f, 58f, 10f, 5f)      // x, y, largeur, hauteur (sur la voiture)
private val GRANDE_PLAQUE = floatArrayOf(38f, 98f, 124f, 34f)    // plaque rognée et agrandie
private const val Y_TEXTE = 150f

private fun avancement(t: Float, debut: Float, fin: Float) = ((t - debut) / (fin - debut)).coerceIn(0f, 1f)
private fun adoucir(x: Float) = FastOutSlowInEasing.transform(x)
private fun lerp(a: Float, b: Float, x: Float) = a + (b - a) * x

/** Moment où la ligne de lecture passe sur l'abscisse x. */
private fun passage(x: Float) = lerp(SEGMENTATION, LECTURE - 200f, (x - 40f) / 120f)

private val LEGENDES = listOf(
    "Une voiture se présente devant la caméra",
    "YOLOv8 trouve la plaque dans la photo",
    "OpenCV rogne la plaque et isole chaque caractère",
    "Le SVM lit chaque caractère, puis la plaque est reconstruite",
)

@Composable
private fun ScenePresentation(modifier: Modifier) {
    val infini = rememberInfiniteTransition(label = "scenario")
    val t by infini.animateFloat(0f, CYCLE, infiniteRepeatable(tween(CYCLE.toInt(), easing = LinearEasing)), label = "t")
    val mesure = rememberTextMeasurer()
    val couleurs = MaterialTheme.colorScheme
    val etape = when {
        t < ARRIVEE -> 0
        t < FLASH -> 1
        t < SEGMENTATION -> 2
        else -> 3
    }
    Column(modifier, horizontalAlignment = Alignment.CenterHorizontally) {
        Canvas(Modifier.fillMaxWidth().aspectRatio(200f / HAUTEUR)) {
            scene(t, mesure, route = couleurs.onSurfaceVariant, accent = couleurs.primary)
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf("Détecter", "Découper", "Lire").forEachIndexed { i, nom ->
                val active = etape == i + 1
                val faite = etape > i + 1
                val couleur = if (active || faite) Vert else couleurs.onSurfaceVariant.copy(alpha = 0.6f)
                Text(
                    (if (faite) "✓ " else "${i + 1}. ") + nom,
                    style = MaterialTheme.typography.labelLarge,
                    fontWeight = if (active) FontWeight.Bold else FontWeight.Medium,
                    color = couleur,
                    modifier = Modifier
                        .background(if (active) Vert.copy(alpha = 0.12f) else Color.Transparent, RoundedCornerShape(50))
                        .border(1.dp, couleur.copy(alpha = if (active) 0.8f else 0.35f), RoundedCornerShape(50))
                        .padding(horizontal = 12.dp, vertical = 5.dp),
                )
            }
        }
        Spacer(Modifier.height(8.dp))
        Text(
            LEGENDES[etape], style = MaterialTheme.typography.bodyMedium, color = couleurs.onSurfaceVariant,
            textAlign = TextAlign.Center, modifier = Modifier.heightIn(min = 40.dp),
        )
    }
}

private fun DrawScope.scene(t: Float, mesure: TextMeasurer, route: Color, accent: Color) {
    val u = size.width / 200f
    fun p(x: Float, y: Float) = Offset(x * u, y * u)
    val sortie = 1f - avancement(t, DEPART, DEPART + 500f)       // tout s'efface quand la voiture repart

    // Route fixe : ce sont les roues qui tournent selon le chemin parcouru
    val yRoute = 86f
    drawLine(route.copy(alpha = 0.35f), p(0f, yRoute), p(200f, yRoute), strokeWidth = 1.5f * u)
    var xr = 4f
    while (xr < 200f) {
        drawLine(route.copy(alpha = 0.5f), p(xr, yRoute + 6f), p(xr + 12f, yRoute + 6f), strokeWidth = 2.5f * u,
            cap = StrokeCap.Round)
        xr += 24f
    }

    // Position de la voiture : arrive, s'arrête, repart
    val xVoiture = when {
        t < ARRIVEE -> -210f * (1f - adoucir(t / ARRIVEE))
        t < DEPART -> 0f
        else -> { val a = avancement(t, DEPART, CYCLE - 200f); 230f * a * a }
    }
    val enMouvement = t < ARRIVEE * 0.85f || t > DEPART + 150f
    translate(left = xVoiture * u) {
        if (enMouvement) {
            listOf(38f to 28f, 52f to 20f, 66f to 24f).forEach { (y, l) ->
                drawLine(route.copy(alpha = 0.45f), p(2f - l, y), p(2f, y), strokeWidth = 2f * u, cap = StrokeCap.Round)
            }
        }
        drawOval(Color.Black.copy(alpha = 0.12f), topLeft = p(14f, yRoute - 5f), size = Size(176f * u, 8f * u))
        carrosserie(u, phare = 0.75f + 0.25f * sin(t / 160f))
        val tour = xVoiture / (14f * 2f * Math.PI.toFloat())        // roulement sans glisser
        roue(p(54f, 70f), 14f * u, tour)
        roue(p(150f, 70f), 14f * u, tour)
    }

    // 1. Détection : le cadre se resserre de la voiture vers la plaque, puis l'étiquette YOLO
    if (t in ARRIVEE..(DEPART + 500f)) {
        val a = adoucir(avancement(t, ARRIVEE, VISEUR))
        val pp = PETITE_PLAQUE
        // le cadre suit la voiture quand elle repart
        val x0 = lerp(4f, pp[0] - 3f, a) + xVoiture; val y0 = lerp(18f, pp[1] - 3f, a)
        val x1 = lerp(196f, pp[0] + pp[2] + 3f, a) + xVoiture; val y1 = lerp(84f, pp[1] + pp[3] + 3f, a)
        coins(p(x0, y0), p(x1, y1), Vert.copy(alpha = sortie), 1.6f * u)
        if (t > VISEUR) {
            val e = mesure.measure("plaque 0,78", TextStyle(fontSize = (5.5f * u).toSp(), fontWeight = FontWeight.Bold))
            val haut = p(x0, y0 - 1.5f)
            drawRect(Vert.copy(alpha = sortie * avancement(t, VISEUR, VISEUR + 200f)),
                topLeft = Offset(haut.x, haut.y - e.size.height), size = Size(e.size.width + 4f * u, e.size.height.toFloat()))
            drawText(e, color = Color.White, topLeft = Offset(haut.x + 2f * u, haut.y - e.size.height),
                alpha = sortie * avancement(t, VISEUR, VISEUR + 200f))
        }
    }

    // 2. Rognage : la plaque sort de la voiture et s'agrandit
    if (t >= FLASH && sortie > 0f) {
        val a = adoucir(avancement(t, FLASH, ROGNAGE))
        val (px, py, pw, ph) = PETITE_PLAQUE.toList()
        val (gx, gy, gw, gh) = GRANDE_PLAQUE.toList()
        val x = lerp(px, gx, a); val y = lerp(py, gy, a); val w = lerp(pw, gw, a); val h = lerp(ph, gh, a)
        drawRoundRect(Color.Black.copy(alpha = 0.15f * sortie), topLeft = p(x + 1.2f, y + 1.8f), size = Size(w * u, h * u),
            cornerRadius = CornerRadius(3f * u * a))
        drawRoundRect(Color.White.copy(alpha = sortie), topLeft = p(x, y), size = Size(w * u, h * u),
            cornerRadius = CornerRadius(3f * u * a))
        drawRoundRect(Color(0xFF1F2A37).copy(alpha = sortie), topLeft = p(x, y), size = Size(w * u, h * u),
            cornerRadius = CornerRadius(3f * u * a), style = Stroke(width = max(0.6f, 1.4f * a) * u))
        // Caractères imprimés sur la plaque
        val alphaTexte = avancement(t, ROGNAGE - 250f, ROGNAGE) * sortie
        if (alphaTexte > 0f) {
            val yc = GRANDE_PLAQUE[1] + GRANDE_PLAQUE[3] / 2f
            JETONS.forEach { j ->
                if (j.caractere) {
                    centrer(mesure, j.texte, p(j.x, yc), 19f * u, Color(0xFF111827), alphaTexte)
                } else {
                    drawLine(Color(0xFF111827).copy(alpha = alphaTexte), p(j.x, yc - 10f), p(j.x, yc + 10f), strokeWidth = 1.4f * u)
                }
            }
        }
    }

    // 2 bis. Segmentation : un cadre par caractère, l'un après l'autre
    if (t >= ROGNAGE && sortie > 0f) {
        val yc = GRANDE_PLAQUE[1] + GRANDE_PLAQUE[3] / 2f
        JETONS.filter { it.caractere }.forEachIndexed { k, j ->
            val debut = ROGNAGE + 120f + k * 190f
            val a = avancement(t, debut, debut + 160f)
            if (a > 0f) {
                val lu = t >= passage(j.x)
                val gonfle = 1f + 0.25f * (1f - a)
                val w = 10.5f * gonfle; val h = 21f * gonfle
                if (lu) drawRect(Vert.copy(alpha = 0.16f * sortie), topLeft = p(j.x - w / 2f, yc - h / 2f), size = Size(w * u, h * u))
                drawRect(Vert.copy(alpha = a * sortie), topLeft = p(j.x - w / 2f, yc - h / 2f), size = Size(w * u, h * u),
                    style = Stroke(width = 1.1f * u))
            }
        }
    }

    // 3. Lecture : la ligne balaie la plaque, chaque caractère lu descend dans le texte
    if (t >= SEGMENTATION && sortie > 0f) {
        val g = GRANDE_PLAQUE
        if (t < LECTURE) {
            val xs = lerp(40f, 160f, avancement(t, SEGMENTATION, LECTURE - 200f))
            drawRect(Brush.horizontalGradient(listOf(Color.Transparent, accent.copy(alpha = 0.25f)), startX = (xs - 10f) * u, endX = xs * u),
                topLeft = p(xs - 10f, g[1] + 1f), size = Size(10f * u, (g[3] - 2f) * u))
            drawLine(accent, p(xs, g[1] - 3f), p(xs, g[1] + g[3] + 3f), strokeWidth = 1.4f * u, cap = StrokeCap.Round)
        }
        val yc = g[1] + g[3] / 2f
        JETONS.forEach { j ->
            val a = adoucir(avancement(t, passage(j.x), passage(j.x) + 380f))
            if (a > 0f) {
                val y = lerp(yc, Y_TEXTE, a)
                if (j.caractere) {
                    centrer(mesure, j.texte, p(j.x, y), 15f * u, accent, a * sortie, gras = true)
                } else {
                    drawLine(accent.copy(alpha = a * sortie), p(j.x, y - 7f), p(j.x, y + 7f), strokeWidth = 1.6f * u)
                }
            }
        }
        // Type de plaque, une fois tout lu
        val b = avancement(t, LECTURE, LECTURE + 400f) * sortie
        if (b > 0f) {
            centrer(mesure, "✓ Marocaine normale", p(100f, 169f), 8.5f * u, Vert, b, gras = true)
        }
    }

    // Flash de l'appareil photo
    if (t in VISEUR..FLASH) {
        drawRect(Color.White.copy(alpha = 0.85f * (1f - avancement(t, VISEUR, FLASH))))
    }
}

/** Texte centré sur un point ; la taille est la hauteur de police voulue, en pixels. */
private fun DrawScope.centrer(mesure: TextMeasurer, texte: String, centre: Offset, taillePx: Float, couleur: Color,
                              alpha: Float, gras: Boolean = false) {
    val r = mesure.measure(
        texte,
        TextStyle(fontSize = taillePx.toSp(), fontWeight = if (gras) FontWeight.Bold else FontWeight.SemiBold,
            fontFamily = FontFamily.SansSerif),
    )
    drawText(r, color = couleur, topLeft = Offset(centre.x - r.size.width / 2f, centre.y - r.size.height / 2f),
        alpha = alpha.coerceIn(0f, 1f))
}

/** Coins d'un viseur (quatre équerres) entre deux points. */
private fun DrawScope.coins(a: Offset, b: Offset, couleur: Color, epaisseur: Float) {
    val l = min(b.x - a.x, b.y - a.y) * 0.32f
    listOf(a to Offset(1f, 1f), Offset(b.x, a.y) to Offset(-1f, 1f), Offset(a.x, b.y) to Offset(1f, -1f), b to Offset(-1f, -1f))
        .forEach { (c, d) ->
            drawLine(couleur, c, Offset(c.x + d.x * l, c.y), strokeWidth = epaisseur, cap = StrokeCap.Round)
            drawLine(couleur, c, Offset(c.x, c.y + d.y * l), strokeWidth = epaisseur, cap = StrokeCap.Round)
        }
}

private fun DrawScope.carrosserie(u: Float, phare: Float) {
    fun p(x: Float, y: Float) = Offset(x * u, y * u)
    val caisse = Path().apply {
        moveTo(12f * u, 72f * u)
        lineTo(10f * u, 56f * u)
        quadraticTo(10f * u, 46f * u, 22f * u, 45f * u)
        lineTo(54f * u, 43f * u)
        cubicTo(62f * u, 34f * u, 70f * u, 25f * u, 82f * u, 24f * u)
        lineTo(116f * u, 23f * u)
        cubicTo(126f * u, 23f * u, 134f * u, 32f * u, 144f * u, 42f * u)
        lineTo(178f * u, 47f * u)
        quadraticTo(190f * u, 49f * u, 190f * u, 58f * u)
        lineTo(190f * u, 72f * u)
        close()
    }
    drawPath(caisse, Brush.verticalGradient(listOf(Rouge.copy(alpha = 0.92f), Rouge), startY = 22f * u, endY = 72f * u))
    // Passages de roue
    drawCircle(Color.Black.copy(alpha = 0.28f), radius = 17f * u, center = p(54f, 70f))
    drawCircle(Color.Black.copy(alpha = 0.28f), radius = 17f * u, center = p(150f, 70f))
    // Vitres
    val vitre = Color(0xFFDCEBFA)
    drawPath(Path().apply {
        moveTo(62f * u, 42f * u); cubicTo(68f * u, 34f * u, 74f * u, 28f * u, 84f * u, 28f * u)
        lineTo(98f * u, 28f * u); lineTo(98f * u, 42f * u); close()
    }, vitre)
    drawPath(Path().apply {
        moveTo(103f * u, 42f * u); lineTo(103f * u, 28f * u); lineTo(115f * u, 28f * u)
        cubicTo(122f * u, 28f * u, 128f * u, 34f * u, 135f * u, 42f * u); close()
    }, vitre)
    // Ligne de porte, poignée, bas de caisse
    drawLine(Color.Black.copy(alpha = 0.25f), p(100f, 44f), p(100f, 66f), strokeWidth = 1.2f * u)
    drawRoundRect(Color.White.copy(alpha = 0.7f), topLeft = p(86f, 48f), size = Size(8f * u, 2.2f * u),
        cornerRadius = CornerRadius(1f * u))
    drawRoundRect(Color.White.copy(alpha = 0.7f), topLeft = p(122f, 48f), size = Size(8f * u, 2.2f * u),
        cornerRadius = CornerRadius(1f * u))
    drawLine(Color.Black.copy(alpha = 0.18f), p(14f, 64f), p(188f, 64f), strokeWidth = 1f * u)
    // Phare avant (pulse) et son faisceau, feu arrière
    drawRoundRect(Color(0xFFFFD54F), topLeft = p(182f, 51f), size = Size(7f * u, 4.5f * u),
        cornerRadius = CornerRadius(1.5f * u))
    drawPath(Path().apply {
        moveTo(189f * u, 53f * u); lineTo(200f * u, 48f * u); lineTo(200f * u, 60f * u); close()
    }, Brush.horizontalGradient(listOf(Color(0xFFFFE082).copy(alpha = 0.55f * phare), Color.Transparent),
        startX = 189f * u, endX = 200f * u))
    drawRoundRect(Color(0xFF7A1F1F), topLeft = p(10f, 50f), size = Size(4f * u, 6f * u),
        cornerRadius = CornerRadius(1f * u))
    // Petite plaque à l'arrière, cadre vert comme une détection
    drawRoundRect(Color.White, topLeft = p(14f, 58f), size = Size(10f * u, 5f * u), cornerRadius = CornerRadius(0.8f * u))
    drawRoundRect(Color(0xFF2E7D5B), topLeft = p(12.5f, 56.5f), size = Size(13f * u, 8f * u),
        cornerRadius = CornerRadius(1f * u), style = Stroke(width = 1f * u))
}

private fun DrawScope.roue(centre: Offset, rayon: Float, tour: Float) {
    drawCircle(Color(0xFF1F2A37), radius = rayon, center = centre)                 // pneu
    drawCircle(Color(0xFFC9CED6), radius = rayon * 0.6f, center = centre)          // jante
    val angle = tour * 2f * Math.PI.toFloat()
    repeat(5) { i ->                                                                // rayons qui tournent
        val a = angle + i * (2f * Math.PI.toFloat() / 5f)
        drawLine(
            Color(0xFF5B6573),
            centre,
            Offset(centre.x + cos(a) * rayon * 0.56f, centre.y + sin(a) * rayon * 0.56f),
            strokeWidth = rayon * 0.14f, cap = StrokeCap.Round,
        )
    }
    drawCircle(Color(0xFF1F2A37), radius = rayon * 0.16f, center = centre)         // moyeu
}
