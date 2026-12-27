@echo off
REM Construit l'APK release de PlaqueScan et l'installe sur le telephone branche en USB.
REM Prerequis : JDK 17, SDK Android (platform 35), telephone en mode developpeur avec le debogage USB autorise.
REM   installer_apk.bat          construit puis installe
REM   installer_apk.bat sans     installe l'APK deja construit (mobile\PlaqueScan.apk), sans reconstruire
cd /d "%~dp0"

if "%LOCALAPPDATA%"=="" set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"
set "ADB=%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"
if not exist "%ADB%" (
    echo ERREUR : adb introuvable dans "%ADB%". Installez le SDK Android ^(Android Studio^).
    pause
    exit /b 1
)

if /i "%~1"=="sans" goto installer

if "%JAVA_HOME%"=="" for /d %%J in ("%ProgramFiles%\Eclipse Adoptium\jdk-17*") do set "JAVA_HOME=%%J"
if "%JAVA_HOME%"=="" (
    echo ERREUR : JDK 17 introuvable. Installez-le ou definissez JAVA_HOME.
    pause
    exit /b 1
)
echo Construction de l'APK release ^(JDK : %JAVA_HOME%^)...
pushd PlaquesMobile
call gradlew.bat assembleRelease
if errorlevel 1 (
    popd
    echo ERREUR : la construction a echoue.
    pause
    exit /b 1
)
popd
copy /y "PlaquesMobile\app\build\outputs\apk\release\app-release.apk" "PlaqueScan.apk" >nul
echo APK : %~dp0PlaqueScan.apk

:installer
if not exist "PlaqueScan.apk" (
    echo ERREUR : PlaqueScan.apk n'existe pas encore. Lancez installer_apk.bat sans argument.
    pause
    exit /b 1
)
"%ADB%" get-state >nul 2>&1
if errorlevel 1 (
    echo Aucun telephone detecte. Branchez-le en USB, activez le debogage USB et acceptez la demande sur l'ecran.
    pause
    exit /b 1
)
echo Installation sur le telephone...
"%ADB%" install -r "PlaqueScan.apk"
if errorlevel 1 (
    echo Si l'installation est refusee ^(signature differente^), desinstallez d'abord l'ancienne version :
    echo   "%ADB%" uninstall ma.emsi.plaques
    pause
    exit /b 1
)
"%ADB%" shell am start -n ma.emsi.plaques/.MainActivity >nul
echo PlaqueScan est installe et lance sur le telephone.
pause
