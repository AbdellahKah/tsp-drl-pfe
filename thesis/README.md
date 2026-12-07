# Mémoire PFE — version v1.3 remise à l’encadrant

Version confirmée par l’auteur : archive `Memoire_PFE_v1_3.zip`, PDF du 16 novembre 2026 à 19:55 (108 pages). Les fichiers `main.tex`, `main.pdf`, `main.bbl`, `references.bib`, les figures et les logos sont repris sans modification de cette archive. Le PDF original est conservé ; il n’est jamais remplacé par la compilation locale.

- [PDF v1.3 remis à l’encadrant](main.pdf)
- [Source LaTeX v1.3](main.tex)
- [Bibliographie](references.bib)
- [Note de relecture](NOTE_RELECTURE_SUPERVISEUR.txt)
- [Résultats expérimentaux archivés](evidence/PFE_Multiseed_Results_v1_2.zip)
- Ancienne version conservée : [PDF v1.2](submitted_main.pdf) et [source v1.2](Memoire_PFE_multiseed_v1_2.tex).

## Compilation sous Linux

Depuis la racine du dépôt :

```bash
cd thesis
bash build.sh
```

Le script utilise pdfLaTeX, MakeIndex et le fichier `main.bbl` original. Il effectue les passages nécessaires aux références et à la nomenclature dans un dossier `build-v1.3.*`, sans écraser `main.pdf`. Pour régénérer la bibliographie depuis `references.bib` (BibTeX requis) : `bash build.sh --bibtex`.

Installer une distribution TeX Live complète si des paquets LaTeX ou des polices sont manquants. Sous Fedora, `sudo dnf install texlive-scheme-full` est une option complète, mais volumineuse ; si les outils sont déjà présents, il n’est pas nécessaire de réinstaller TeX Live. Avec un éditeur LaTeX, ouvrir `thesis/main.tex` en tant que document maître, compiler depuis `thesis/`, puis générer la nomenclature et relancer pdfLaTeX. Les numéros de pages peuvent varier selon les versions des polices et de TeX Live. Les avertissements de mise en page (Overfull/Underfull) ne sont pas des erreurs de dépendances.

## Vérification

Compilation propre effectuée sous Linux avec pdfLaTeX et MakeIndex, à partir du fichier `.bbl` fourni : aucune citation ni référence indéfinie dans le journal final. Le PDF de vérification contient 110 pages ; le PDF remis à l’encadrant reste celui de 108 pages. Le contenu scientifique n’a pas été modifié.
