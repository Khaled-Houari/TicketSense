# TicketSense — routage de tickets par NLP

Classer automatiquement des demandes de support rédigées en français : facturation, connexion, livraison, incident technique, résiliation, information. Un score faible conduit à une revue humaine.

## Exécution

Python 3.11+ :

```bash
python -m venv .venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
# Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate
python -m src.train
python -m src.predict "Je ne peux plus accéder à mon compte"
python -m unittest discover -s tests -v
```

## Approche

- Corpus fictif de 2 880 tickets et 72 familles de formulations. Aucun ticket ou client réel.
- Découpage par famille : chaque formulation de base appartient à un seul ensemble. Cela limite les doublons entre entraînement, validation et test.
- Baseline majoritaire, TF-IDF mots et caractères, régression logistique multiclasses.
- Seuil d'abstention choisi sur validation (cible illustrative de 80 % d’exactitude et de 20 % de couverture minimale sur validation, avec un score minimal fixé à 0,40) ; sinon revue humaine systématique.
- Mesures : macro-F1, couverture et exactitude conditionnelle sur les tickets acceptés.

## Résultats

[Rapport JSON](reports/metrics.json)

![Matrice de confusion sur les formulations de test](reports/confusion.png)

Sur le nouveau test synthétique de 480 tickets, macro-F1 = **0,846** (baseline majoritaire : 0,048). Le seuil 0,40 accepte 80,0 % des tickets ; leur exactitude est de 90,6 %. La catégorie connexion demeure la moins bien reconnue (rappel = 50,0 %). Les résultats de la première version ont été remplacés par ce nouveau benchmark, non directement comparable.

## Limites

Les textes produits par gabarits sont beaucoup moins diversifiés que des tickets authentiques. Les familles sont proches sémantiquement ; ce protocole ne constitue pas une validation métier. Le score n'est pas une probabilité calibrée. Il faudrait des tickets annotés, anonymisés, des contrôles de dérive, des données hors domaine et une évaluation humaine avant usage opérationnel.

## Provenance et version du benchmark

Corpus synthétique généré par `src/generate.py`, sans véritables tickets, personnes ou fichiers externes. Le benchmark révisé comporte 8 familles d'apprentissage, 2 de validation et 2 de test par catégorie. Les six familles de la première version ont toutes été transférées dans l'apprentissage ; les familles de validation et de test ont été écrites séparément pour cette version. Les résultats des deux versions ne sont donc pas directement comparables.

Les versions de référence sont indiquées dans `requirements-reference.txt` ; le fichier `requirements.txt` conserve des plages compatibles.
