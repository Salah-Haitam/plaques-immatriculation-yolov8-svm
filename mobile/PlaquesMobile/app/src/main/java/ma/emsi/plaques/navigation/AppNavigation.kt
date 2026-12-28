package ma.emsi.plaques.navigation

import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import ma.emsi.plaques.ui.PlaquesViewModel
import ma.emsi.plaques.ui.screens.CameraScreen
import ma.emsi.plaques.ui.screens.HistoryScreen
import ma.emsi.plaques.ui.screens.HomeScreen
import ma.emsi.plaques.ui.screens.ResultScreen
import ma.emsi.plaques.ui.screens.WelcomeScreen

object Routes {
    const val BIENVENUE = "bienvenue"
    const val ACCUEIL = "accueil"
    const val CAMERA = "camera"
    const val RESULTAT = "resultat"
    const val HISTORIQUE = "historique"
}

@Composable
fun AppNavigation(vm: PlaquesViewModel = viewModel()) {
    val nav = rememberNavController()
    val etat by vm.etat.collectAsState()
    val entrees by vm.entrees.collectAsState()
    val versResultat = { nav.navigate(Routes.RESULTAT) { popUpTo(Routes.ACCUEIL) } }

    NavHost(navController = nav, startDestination = Routes.BIENVENUE) {
        composable(Routes.BIENVENUE) {
            // « Commencer » remplace l'écran de bienvenue : le bouton Retour de l'accueil ferme l'application.
            WelcomeScreen(onCommencer = { nav.navigate(Routes.ACCUEIL) { popUpTo(Routes.BIENVENUE) { inclusive = true } } })
        }
        composable(Routes.ACCUEIL) {
            HomeScreen(
                onPrendrePhoto = { nav.navigate(Routes.CAMERA) },
                onImageChoisie = { uri -> vm.analyserPhoto(uri, "Photo de la galerie"); versResultat() },
                onExemple = { nom, legende -> vm.analyserExemple(nom, legende); versResultat() },
                nbHistorique = entrees.size,
                onHistorique = { nav.navigate(Routes.HISTORIQUE) },
            )
        }
        composable(Routes.HISTORIQUE) {
            HistoryScreen(
                entrees = entrees,
                image = vm.historique::image,
                onSupprimer = vm::supprimerDeLHistorique,
                onToutEffacer = vm::effacerHistorique,
                onRetour = { nav.popBackStack() },
            )
        }
        composable(Routes.CAMERA) {
            CameraScreen(
                onPhoto = { uri -> vm.analyserPhoto(uri, "Photo de l'appareil"); versResultat() },
                onRetour = { nav.popBackStack() },
            )
        }
        composable(Routes.RESULTAT) {
            ResultScreen(
                etat = etat,
                onNouvellePhoto = {
                    vm.reinitialiser()
                    nav.navigate(Routes.CAMERA) { popUpTo(Routes.ACCUEIL) }
                },
                onRetour = {
                    vm.reinitialiser()
                    nav.popBackStack(Routes.ACCUEIL, inclusive = false)
                },
            )
        }
    }
}
