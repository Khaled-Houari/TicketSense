"""Generate fictional French support tickets, with template families."""
from pathlib import Path
import itertools, random, csv

TEMPLATES = {
 'facturation': ['ma facture indique un montant inhabituel','un prélèvement a été effectué deux fois',
 'je ne retrouve pas mon reçu de paiement','le tarif facturé est supérieur au prix annoncé',
 'je souhaite contester ce débit sur mon compte','le remboursement de ma commande est toujours absent'],
 'connexion': ['mon mot de passe est refusé','je ne peux plus accéder à mon espace client',
 'le code de vérification ne fonctionne pas','mon identifiant est bloqué après plusieurs essais',
 'la réinitialisation du mot de passe échoue','impossible de me connecter avec mes identifiants'],
 'livraison': ['mon colis est indiqué livré mais je ne le trouve pas','la date de livraison a été repoussée',
 'le suivi de mon colis ne change pas','je dois modifier mon adresse de livraison',
 'la commande est toujours en transit','mon paquet est arrivé avec plusieurs jours de retard'],
 'incident_technique': ['la page affiche une erreur serveur','l application se ferme toute seule',
 'le téléchargement reste bloqué','le site est très lent lorsque je valide le formulaire',
 'une erreur apparaît à chaque ouverture de l application','le bouton ne répond plus sur la page'],
 'resiliation': ['je souhaite mettre fin à mon abonnement','comment arrêter le renouvellement automatique',
 'je voudrais résilier mon contrat en cours','je ne souhaite plus conserver mon offre mensuelle',
 'je veux annuler mon abonnement avant la prochaine échéance','je souhaite clôturer mon contrat définitivement'],
 'information': ['quelles sont les options de votre offre','je voudrais connaître vos conditions générales',
 'pouvez vous préciser les horaires du service','avez vous une documentation pour cette fonctionnalité',
 'je cherche des renseignements sur les offres disponibles','quels services sont inclus dans la formule premium']
}
# Every original template is now development material. The new validation
# and test families below were created separately for this benchmark revision.
NEW = {
 'facturation': [
   'la facture du mois contient des frais inattendus','je demande un duplicata de ma facture',
   'le paiement par carte a été débité en double','je ne comprends pas ce prélèvement supplémentaire',
   'mon relevé bancaire affiche deux paiements identiques','je voudrais récupérer la facture correspondant à mon achat'],
 'connexion': [
   'le lien de récupération du mot de passe a expiré','ma session est bloquée et je ne peux me connecter',
   'je ne reçois pas le code de connexion par courriel','le portail rejette mes identifiants valides',
   'je saisis le bon mot de passe mais accès refusé','je suis incapable de déverrouiller mon compte client'],
 'livraison': [
   'le transporteur ne sait pas où se trouve mon colis','la livraison de la commande prévue ce matin est manquante',
   'le paquet est bloqué au centre de tri du transporteur','mon colis est marqué distribué à une mauvaise adresse',
   'le numéro de suivi indique un retard du transporteur','je voudrais changer le point relais de ma livraison'],
 'incident_technique': [
   'le logiciel affiche un écran blanc puis plante','le formulaire du site renvoie un message erreur',
   'le fichier joint échoue pendant le chargement','une fonctionnalité est indisponible sur le navigateur',
   'le programme se bloque lorsque je clique sur valider','la page de recherche tourne sans jamais afficher de résultat'],
 'resiliation': [
   'je veux désactiver la reconduction de mon contrat','merci de mettre un terme à mon abonnement annuel',
   'comment arrêter mon forfait avant le mois prochain','je demande la fermeture de mon abonnement',
   'pouvez vous interrompre la reconduction tacite de mon offre','je souhaite mettre fin au service et ne plus être abonné'],
 'information': [
   'je cherche une présentation détaillée de vos services','quelles conditions pour bénéficier de cette offre',
   'je voudrais consulter les modalités de la formule','où trouver le catalogue de vos services',
   'pouvez vous préciser les fonctionnalités comprises dans cette formule','je souhaite obtenir des renseignements généraux avant inscription']
}
for label, extra in NEW.items():
    TEMPLATES[label].extend(extra)
PREFIX=['Bonjour,','Bonsoir,','Bonjour à vous,','Merci de votre aide,','Salut,','S’il vous plaît,','']
SUFFIX=['. Pouvez-vous m’aider ?', '. Merci par avance.', '. Que dois-je faire ?', '. Cordialement.',
 '. Cela dure depuis hier.', '. J’attends votre retour.', '.', '. Merci !']
CONTEXT=['',' Depuis mon téléphone.',' Depuis un ordinateur.',' Je suis sur le site.',' Je vous contacte ce matin.']

def generate(seed=42, per_template=40):
    rng=random.Random(seed); rows=[]
    variants=list(itertools.product(PREFIX,SUFFIX,CONTEXT))
    for label,templates in TEMPLATES.items():
        for i,base in enumerate(templates):
            split='train' if i<8 else ('validation' if i<10 else 'test')
            for prefix,suffix,context in rng.sample(variants,per_template):
                rows.append({'text':f'{prefix} {base}{suffix}{context}'.strip(),
                    'label':label,'template_id':f'{label}_{i}','split':split})
    rng.shuffle(rows)
    return rows

if __name__=='__main__':
    Path('data').mkdir(exist_ok=True)
    rows=generate()
    with open('data/tickets.csv','w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
