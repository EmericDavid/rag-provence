"""Erreurs de dépendance, avec des messages lisibles par l'utilisateur.

Chaque message est écrit en français et dit quoi faire : l'API les renvoie tels
quels à l'interface, la commande en ligne de commande les affiche.
"""


class DependencyError(RuntimeError):
    """Un service ou une donnée dont dépend l'assistant manque ou est incompatible."""


class EmbeddingModelMismatchError(DependencyError):
    """La collection a été indexée avec un autre modèle d'embeddings.

    Mélanger deux modèles dans une collection rendrait la recherche fausse sans
    erreur visible : la réindexation doit être demandée explicitement.
    """
