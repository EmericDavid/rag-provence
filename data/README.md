# Textes du Corpus

Un fichier JSON par article dans `articles/` (titre, identifiant de page, identifiant de Révision, texte). Ce sont les textes sur lesquels les mesures du projet ont été faites : 4 036 des 4 037 articles du Manifeste (`corpus/manifeste.json`), téléchargés le 2026-10-31. « Terre cuite provençale » manque, sa Révision ayant changé avant le téléchargement.

## Licence et attribution

Ces textes viennent de Wikipédia en français et sont disponibles sous licence [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.fr). La licence MIT du dépôt ne les couvre pas.

Chaque article est l'oeuvre de ses auteurs, listés dans son historique. Avec les identifiants du fichier :

- Révision utilisée : `https://fr.wikipedia.org/w/index.php?oldid=<revision_id>`
- Historique et auteurs : `https://fr.wikipedia.org/w/index.php?curid=<page_id>&action=history`

Modification apportée : seul le texte brut est repris, tel que l'API MediaWiki l'extrait (extension TextExtracts, titres de sections compris), sans la mise en forme de la page.
