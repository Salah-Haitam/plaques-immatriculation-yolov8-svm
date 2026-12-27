package ma.emsi.plaques.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp

private val Clair = lightColorScheme(
    primary = Bleu, onPrimary = Surface,
    primaryContainer = BleuConteneur, onPrimaryContainer = Texte,
    secondary = Vert, onSecondary = Surface,
    background = Fond, onBackground = Texte,
    surface = Surface, onSurface = Texte,
    surfaceVariant = SurfaceVariante, onSurfaceVariant = TexteSecondaire,
    surfaceContainer = Surface, surfaceContainerHigh = SurfaceVariante,
    outline = Gris, outlineVariant = SurfaceVariante,
    error = Rouge,
)

private val Sombre = darkColorScheme(
    primary = BleuClair, onPrimary = FondSombre,
    primaryContainer = BleuConteneurSombre, onPrimaryContainer = Surface,
    secondary = VertClair, onSecondary = FondSombre,
    background = FondSombre, onBackground = Surface,
    surface = SurfaceSombre, onSurface = Surface,
    surfaceVariant = SurfaceSombreVariante, onSurfaceVariant = TexteSecondaireSombre,
    surfaceContainer = SurfaceSombre, surfaceContainerHigh = SurfaceSombreVariante,
    outline = TexteSecondaireSombre, outlineVariant = SurfaceSombreVariante,
    error = Rouge,
)

val Formes = Shapes(
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(14.dp),
    large = RoundedCornerShape(18.dp),
)

@Composable
fun PlaquesTheme(sombre: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (sombre) Sombre else Clair, typography = Typographie, shapes = Formes, content = content)
}
