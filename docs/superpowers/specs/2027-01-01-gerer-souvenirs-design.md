# Gérer les souvenirs : `memory.py --memories`

## But
Retirer les souvenirs faux ou périmés pour que Jarvis ne s'en serve plus.

## Comportement
1. `--memories` affiche tous les souvenirs de `--user`, numérotés, du plus récent au plus ancien :
   `1. [2027-01-01] L'utilisateur préfère le thé.` Sans souvenir : « Aucun souvenir. », puis fin.
2. `Numéro à supprimer (Entrée pour quitter) : ` Entrée ou fin de saisie : quitte sans rien
   supprimer. Numéro invalide : « Numéro invalide, rien n'a été supprimé. », puis fin.
3. `Supprimer « … » ? [o/N] ` Seul `o` (ou `O`) confirme. Sinon : « Rien n'a été supprimé. »
4. Après suppression : « Souvenir supprimé. La conversation d'origine reste enregistrée. »

Une seule suppression par lancement. Aucun appel au LLM.

## Contraintes
- Utilisateur par défaut hors d'un vrai terminal : refus avant d'ouvrir la base, code de sortie
  non nul, ni liste ni suppression.
- `store.search` ne renvoie que 10 résultats par défaut : lire toutes les pages.
- Supprimer par la clé du souvenir affiché, jamais par une nouvelle recherche.
- `--memories` avec `--say` ou `--thread` : erreur d'usage, plutôt que d'ignorer une option.
- Pas de nouvelle dépendance. Essais réels : `--user demo` uniquement.

## Hors périmètre
Effacer l'historique des sessions, modifier un souvenir, suppression multiple, boucle vocale.
Un fait supprimé peut être réappris si l'utilisateur le redit.

## Approches
- **A. Une commande interactive (choisie)** : simple, aucun identifiant à recopier ; une seule
  suppression par lancement.
- **B. `--list` et `--forget <id>`** : utilisable dans un script, mais identifiants longs, et plus de
  code et de tests.
- **Commandes dans le chat** (écartée) : à distinguer des messages, suppression en pleine session.

## Tests (hors ligne, `InMemoryStore`)
Plus de 10 souvenirs et leur ordre ; suppression confirmée du bon souvenir et message final ;
annulation, Entrée, fin de saisie et numéro invalide (`0`, trop grand, texte) sans suppression ;
souvenirs d'un autre utilisateur intacts ; refus hors terminal ; options incompatibles.
README : une ligne d'exemple et la limite sur l'historique.
