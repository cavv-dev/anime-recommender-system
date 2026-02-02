# Anime Recommender System

**Progetto di Machine Learning, A.A. 2025/2026**

## 1. Scenario e problema analizzato
Il progetto verte sulla realizzazione di un sistema di raccomandazione personalizzato per anime (animazione giapponese). L'obiettivo è analizzare la storia di visione degli utenti della piattaforma _AniList_ per predire quali titoli non ancora visti potrebbero essere di loro gradimento.

Il problema è stato modellato come un **task di classificazione binaria**: dato un utente e un anime, il modello deve predire se l'anime sarà "piaciuto" (1) o "non piaciuto" (0). Questo approccio permette di generare una lista di raccomandazioni ordinando gli anime per probabilità di appartenenza alla classe positiva.

Utilizzando un approccio di **Content-based filtering**, viene addestrato un modello specifico per ogni utente, basandosi sulle caratteristiche intrinseche degli anime che ha già valutato.

## 2. Dataset e caratteristiche
I dati sono stati ottenuti interrogando le API GraphQL di AniList tramite lo script `download_raw_data.py`.

### Anime (`anilist_anime_data.json`)
Il dataset degli anime contiene metadati per circa 22000 titoli.

**Feature estratte:**
- Generi (es. "Action", "Romance")
- Tag (es. "War", "Magic")

### Utenti (`anilist_users_data.json`)
Sono stati scaricati i dati di circa 3000 utenti e le loro liste (Watchlist).

**Contenuto:**
- ID anime
- Punteggio assegnato
- Stato di visione ("Completato", "In pausa", ecc.).

### Preprocessing (`clean_data.py`)
Il file `clean_data.py` si occupa della pipeline di *Data Engineering* e *Feature Engineering*:
1.  **Codifica Feature categoriche:** I generi e i tag degli anime sono stati trasformati in vettori binari tramite **One-Hot Encoding**. Dato che un anime può avere molteplici tag, questa rappresentazione è ideale per descrivere il contenuto.
2.  **Gestione Missing Value:** I valori mancanti nelle feature binarie sono stati riempiti con 0 (`fillna(0)`), assumendo che l'assenza di un tag indichi l'assenza di quella caratteristica.
3.  **Etichettatura:** Questa è stata una fase critica. AniList supporta diverse scale di voto (3, 5, 10, 20, 100 pt). Lo script analizza il voto massimo dato da un utente per inferire la scala utilizzata e normalizza i voti in percentuale.
    - **Soglia:** È stato stabilito che un voto normalizzato _70/100_ corrisponde alla classe **1 (Liked)**, altrimenti **0 (Disliked)**.
4.  **Pulizia e bilanciamento dei dati:**
    - Sono stati rimossi utenti con meno di 10 voti totali.
    - Per garantire la validità statistica del training e della valutazione, sono stati mantenuti solo gli utenti con almeno **7 esempi positivi e 7 negativi**. Questo assicura di avere dati sufficienti per lo split Train/Test (20%) e per la Cross-Validation (5-fold) sulla parte di training.

Il risultato finale sono due file CSV elaborati:
- `anime.csv`: Matrice sparsa delle feature (entry_id + generi e tag).
- `ratings.csv`: Dataset di interazioni utente-anime con target binario `liked`.

## 3. Metodologia: Soluzioni e scelte progettuali

### Modello selezionato: Bernoulli Naive Bayes
Data la natura delle feature (vettori binari sparsi rappresentanti la presenza/assenza di tag), il classificatore **Bernoulli Naive Bayes** è stata la scelta naturale.
- **Codice:** Implementato nella classe `Recommender` in `recommender.py`.
- **Motivazione:** È efficiente computazionalmente, gestisce bene spazi ad alta dimensionalità (molti tag) e funziona bene con dati discreti binari.

### Model development e tuning
Il sistema supporta due modalità di training (metodo `train` in `recommender.py`):
1.  **Normal:** Addestramento standard con parametri di default (`alpha=1.0`, `fit_prior=True`).
2.  **Tuned:** Implementa un'ottimizzazione degli iperparametri tramite **k-fold Cross Validation** (k=5).
    - Vengono testate diverse combinazioni di smoothing (`alpha`: 1-6) e fit delle probabilità a priori delle classi (`fit_prior`: True/False).
    - La metrica guida per la selezione del modello migliore è la **ROC AUC**, preferita all'accuracy per valutare la capacità di ordinamento (ranking) del classificatore, fondamentale per un recommender system.

### Pipeline di valutazione (`test.py`)
Per valutare la soluzione in modo robusto non ci si è limitati a un singolo split.
1.  **User-specific split:** Il dataset viene raggruppato per utente.
2.  **Strategia di validazione:** Per ogni utente, i dati vengono divisi in Train (80%) e Test (20%) in modo stratificato (mantenendo la proporzione di Like/Dislike).
3.  **Aggregazione:** Le predizioni su tutti i test set degli utenti vengono concatenate per calcolare le metriche globali.

## 4. Analisi delle prestazioni

Lo script `test.py` calcola metriche dettagliate sia per il modello "normale" che per quello "tuned". Tra queste:
- **Confusion matrix**
- **Precision**
- **Recall**
- **Accuracy**
- **F1 score**
- **ROC curve**

### Output grafico
Vengono generati grafici ROC (`roc_normal.png` e `roc_tuned.png`) per visualizzare visivamente trade-off tra True Positive Rate e False Positive Rate. Generalmente ci si aspetta che il modello *Tuned* offra un AUC leggermente superiore o una migliore calibrazione delle probabilità, risultando in raccomandazioni più affidabili.

## 5. Considerazioni finali e possibili sviluppi futuri

Il sistema implementato ha dimostrato l'efficacia dell'approccio Content-Based utilizzando Naive Bayes per la raccomandazione di anime. La trasformazione del problema in un task di classificazione binaria, unita a un'attenta fase di preprocessamento e normalizzazione dei voti utente, ha permesso di ottenere un modello capace di distinguere i gusti personali basandosi sui generi e i tag dei titoli. È stata inoltre condotta un'analisi per il tuning degli iperparametri (`alpha` e `fit_prior`) tramite Cross-Validation, che ha confermato la validità del modello.

Per migliorare ulteriormente il sistema, si potrebbero esplorare diverse direzioni. Innanzitutto, sarebbe interessante sperimentare con modelli alternativi come alberi decisionali o Random Forest per catturare relazioni non lineari, oppure approcci diversi per sfruttare le similarità tra utenti. Inoltre, si potrebbe arricchire il set di feature includendo metadati diversi da semplici generi e tag, come le descrizioni testuali, usando tecniche di Natural Language Processing. Un altro aspetto critico da affrontare è la gestione del Cold start, implementando strategie per raccomandare titoli anche a nuovi utenti con pochissime interazioni, magari basandosi inizialmente sulla popolarità globale. Infine, si potrebbe valutare il passaggio dalla classificazione binaria alla regressione per la predizione del voto esatto, ottenendo così un ranking ancora più preciso.

## Istruzioni per l'uso

### Requisiti
Installare le dipendenze:
```
pip install -r requirements.txt
```

### 1. Preparazione dati
Se non presenti, scaricare e pulire i dati (potrebbe richiedere tempo per il download):
```
python download_raw_data.py
python clean_data.py
```
*I file `anime.csv` e `ratings.csv` verranno generati.*

### 2. Valutazione modello
Per eseguire il test massivo su tutti gli utenti scaricati e generare i report delle metriche:
```
python test.py
```
L'output a terminale mostrerà le performance aggregate.

### 3. Utilizzo reale (`use.py`)
Lo script `use.py` permette di generare raccomandazioni per un utente reale di AniList.
Esempio:
```
python use.py --username cavv
```

### Risultati attesi
Il sistema restituirà una lista di titoli affini ai generi e ai tag che l'utente ha storicamente apprezzato. Grazie al tuning, il modello tende a penalizzare i generi che l'utente ha votato negativamente, offrendo suggerimenti più mirati rispetto alla semplice popolarità.
