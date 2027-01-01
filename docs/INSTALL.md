# Guide d'installation débutant — Felsic Studio

Ce guide vous explique pas à pas comment installer et lancer **Felsic Studio** sur **Windows** ou **Linux**, sans connaissances techniques préalables.

---

## 1. Ce qu'il vous faut avant de commencer

- **Un PC avec carte graphique NVIDIA** (RTX série 30, 40 ou 50 recommandée).
- **Pilotes NVIDIA à jour** (via *NVIDIA App* sous Windows, ou les pilotes propriétaires NVIDIA sous Linux).
- **De l'espace disque libre** :
  - ~500 Mo pour l'application Felsic.
  - Entre **8 Go et 25 Go** par modèle IA téléchargé (selon le modèle choisi).
- **Connexion Internet** uniquement pour le téléchargement initial des modèles (ensuite tout fonctionne **100 % en local**, hors ligne).

---

## 2. Installation en 3 étapes

### Option A — Version précompilée (recommandée)
1. Rendez-vous sur la page des **Releases** du dépôt `cobra91/felsic` sur GitHub.
2. Téléchargez l'archive correspondant à votre système (**Windows** ou **Linux**).
3. Décompressez-la dans un dossier simple (ex. `C:\Felsic` sous Windows ou `~/felsic` sous Linux).

### Option B — Compiler depuis les sources (avancé)
Si aucune release récente n'est disponible pour votre système :

- **Windows (PowerShell)** :
  ```powershell
  pwsh -NoProfile -File tools\build-desktop.ps1
  ```
- **Linux (Bash)** :
  ```bash
  ./tools/build-desktop.sh
  ```

---

## 3. Premier lancement

1. **Lancez Felsic Studio** (`felsic-studio.exe` sous Windows, `./felsic-studio` sous Linux).
2. Le moteur local (`felsicd`) démarre automatiquement en arrière-plan.
3. Vérifiez dans l'onglet **Modèles** (menu de gauche) que votre carte graphique est détectée.
4. Choisissez votre premier modèle (par exemple un modèle de **Chat** ou d'**Image**) et cliquez sur **Télécharger**.
   - Une barre de progression et la taille téléchargée s'affichent pendant le transfert.
   - Vous pouvez aussi suivre l'avancement dans l'onglet **Tasks** (en activant le *Mode expert* dans la barre latérale).
5. Une fois terminé, retournez sur l'écran principal et tapez votre première demande !

---

## 4. Où sont stockés vos fichiers ?

- **Modèles téléchargés** : dans le dossier `models/` à côté de l'application (ex. `C:\Felsic\models\minicpm-o-5.5`).
- **Images et vidéos générées** : dans le dossier `outputs/`.

> **Astuce** : si vous avez déjà téléchargé des modèles ailleurs sur votre PC, cliquez sur **Importer...** sur la carte du modèle au lieu de le retélécharger.

---

## 5. Dépannage rapide

| Symptôme | Solution simple |
| --- | --- |
| Bandeau rouge *« Local engine (felsicd) is not reachable »* | Fermez et relancez **Felsic Studio**. Vérifiez qu'un antivirus ou pare-feu ne bloque pas `felsicd.exe` sur `127.0.0.1:8090`. |
| Le téléchargement reste affiché en cours | Ouvrez l'onglet **Tasks** (*Mode expert*) pour voir le volume exact écrit sur disque. Vérifiez votre espace disque disponible. |
| Le moniteur GPU ne bouge pas | Vérifiez que le moteur local (`felsicd`) est bien démarré. S'il est arrêté, relancez l'application. |
| Mémoire vidéo (VRAM) insuffisante | Choisissez une version plus légère du modèle (ex. `Q2` ou `Q3` au lieu de `Q4`) ou fermez les jeux / navigateurs lourds. |

---

## 6. Mode expert (optionnel)

Par défaut, l'interface reste volontairement simple. Si vous avez **2 cartes graphiques** ou souhaitez voir la mémoire VRAM en temps réel, activez l'interrupteur **Mode expert** en bas de la barre latérale pour accéder aux onglets **Monitor** et **Tasks**, ainsi qu'aux modes *Parallèle (cross)* et *Combiné (split)*.
