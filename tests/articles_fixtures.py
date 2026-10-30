"""Articles de fixture pour les tests du pipeline.

ATTENTION : ces textes sont INVENTÉS pour les tests. Les communes, le monument,
les dates et les faits décrits n'existent pas. Aucun passage n'est repris de
Wikipédia. Les deux communes voisines ont volontairement les mêmes sections et
des histoires qui ne nomment jamais la commune dans le corps du texte : seul le
préfixe titre de l'article > titre de la section permet de les distinguer.
"""

from rag_provence.articles import Article

VALMORIANE_HISTOIRE = (
    "Le village a été fondé en 1187 par des bergers venus des hauts pâturages. "
    "Ils s'installent autour d'une source qui ne tarit jamais, même en plein été. "
    "Une chapelle de bois est élevée dès 1203 sur un replat qui domine la vallée. "
    "Au quatorzième siècle, une épidémie décime le tiers des habitants et plusieurs "
    "hameaux sont abandonnés. "
    "Les survivants se regroupent derrière une enceinte de pierre sèche. "
    "En 1456, le seigneur local accorde une charte de franchises qui supprime la corvée. "
    "Le marché hebdomadaire du mardi est créé à cette occasion. "
    "Pendant les guerres de religion, la population se réfugie dans les grottes "
    "voisines et la chapelle est incendiée. "
    "Elle est reconstruite en pierre en 1612 grâce aux dons des familles de muletiers. "
    "Au dix-huitième siècle, la culture du mûrier et l'élevage du ver à soie "
    "enrichissent quelques familles. "
    "Une filature s'ouvre en 1764 au bord du torrent et emploie une quarantaine "
    "d'ouvrières. "
    "La Révolution transforme le seigneur en simple propriétaire et la mairie "
    "s'installe dans l'ancienne halle. "
    "Le chemin de fer n'atteint jamais la vallée, ce qui préserve les ruelles "
    "médiévales de toute transformation. "
    "Après 1950, la filature ferme et les jeunes partent travailler dans les villes "
    "de la côte. "
    "Depuis 1990, des artisans et des familles venues d'ailleurs repeuplent peu à peu "
    "le centre ancien."
)

VALMORIANE = Article(
    title="Valmoriane",
    page_id=900001,
    revision_id=7100001,
    text=(
        "Valmoriane est une commune imaginaire du moyen pays, créée pour les tests.\n"
        "\n"
        "== Histoire ==\n"
        f"{VALMORIANE_HISTOIRE}\n"
        "\n"
        "== Géographie ==\n"
        "La commune occupe un vallon exposé au sud, entre deux crêtes calcaires. "
        "Le torrent de la Caillolle la traverse d'est en ouest.\n"
        "\n"
        "== Patrimoine ==\n"
        "=== Pont de la Vierge ===\n"
        "Ce pont à une seule arche enjambe le torrent de la Caillolle. "
        "Il date de 1689 et abrite une niche contenant une statue de pierre.\n"
        "\n"
        "=== Fontaine des muletiers ===\n"
        "La fontaine, alimentée par la source du village, possède trois bassins "
        "étagés qui servaient à abreuver les mules.\n"
    ),
)

VALMOREZE = Article(
    title="Valmorèze",
    page_id=900002,
    revision_id=7100002,
    text=(
        "Valmorèze est une commune imaginaire voisine, créée pour les tests.\n"
        "\n"
        "== Histoire ==\n"
        "Le village a été fondé en 1342 par des verriers attirés par la forêt de "
        "chênes et par le sable de la rivière. "
        "Un four à verre fonctionne sans interruption jusqu'en 1789. "
        "La halle couverte est bâtie en 1520 pour abriter la foire de la Saint-Michel.\n"
        "\n"
        "== Géographie ==\n"
        "La commune s'étend sur un plateau boisé, au nord de la vallée voisine. "
        "La rivière de l'Escarelle marque sa limite méridionale.\n"
        "\n"
        "== Patrimoine ==\n"
        "L'église, de style roman, possède un clocher carré et un portail "
        "orné de feuillages sculptés. "
        "Le musée du verre expose des bouteilles et des flacons fabriqués sur place.\n"
    ),
)

TOUR_DE_GUET = Article(
    title="Tour de guet de Pierrefaucon",
    page_id=900003,
    revision_id=7100003,
    text=(
        "La tour de guet de Pierrefaucon est un monument imaginaire, créé pour les "
        "tests.\n"
        "\n"
        "== Description ==\n"
        "La tour mesure vingt mètres de hauteur et son escalier compte "
        "quatre-vingt-dix marches. "
        "Elle surveillait autrefois la route du sel.\n"
        "\n"
        "== Histoire ==\n"
        "Elle a été bâtie en 1294 pour prévenir les villages des incursions de bandes "
        "armées. Les signaux se faisaient par des feux allumés au sommet.\n"
    ),
)

ALL_ARTICLES = [VALMORIANE, VALMOREZE, TOUR_DE_GUET]
