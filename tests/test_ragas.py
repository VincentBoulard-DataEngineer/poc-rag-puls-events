"""
RAGAS evaluation of the RAG pipeline.

Runs 10 annotated questions through the full pipeline:
  1. Extract filters from the question (LLM)
  2. Search FAISS index with metadata filters
  3. Regroup chunks into a context string
  4. Generate a response (LLM)

Collects question, generated answer, retrieved contexts and ground_truth, then evaluates with RAGAS metrics:
  - faithfulness     : is the answer grounded in the retrieved context?
  - answer_relevancy : does the answer address the question?
  - context_precision: are the retrieved chunks mostly relevant?
  - context_recall   : does the context cover the ground_truth content?

Results are printed as a summary table.
"""

import argparse
import json
import locale
import logging
import os
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections.answer_relevancy import AnswerRelevancy
from ragas.metrics.collections.context_precision import ContextPrecision
from ragas.metrics.collections.context_recall import ContextRecall
from ragas.metrics.collections.faithfulness import Faithfulness

load_dotenv()

locale.setlocale(locale.LC_TIME, "fr_FR.UTF-8")

DEFAULT_CHAT_MODEL = "mistral-large-latest"
DEFAULT_RAGAS_MODEL = "mistral-large-latest"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_SEARCH_K = 5
DEFAULT_FETCH_K = 500
DEFAULT_MAX_CONTEXT_LENGTH = 6000

INDEX_DIR = Path("data/faiss_index")
LOG_DIR = Path("data/logs")
EMBEDDING_MODEL = "mistral-embed"

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level = logging.INFO,
    format = "%(asctime)s %(levelname)s: %(message)s",
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(f"{LOG_DIR}/test_ragas.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

ANNOTATED_DATASET = [
    {
        # 1. Ville et type d'événement
        "question": "Y a-t-il des concerts prévus à Lille ?",
        "ground_truth": (
            "Dynamite Shakers et Jools en concert le 25 avril 2026 à l'Aéronef (8€/5€), Lucrecia Dalt en concert le "
            "11 mai 2026 à l'Aéronef (8€), ou encore le Festival des Grandes-orgues de Notre-Dame de la Treille du "
            "11 avril au 9 mai 2026 (participation libre)."
        ),
    },
    {
        # 2. Ville et date
        "question": "Quels événements culturels à Cambrai en mai 2026 ?",
        "ground_truth": (
            "Le 23 mai 2026 au Musée des Beaux-Arts de Cambrai : \"Museum stories – Saison 1\" (dès 15h) et \"Visites "
            "à la lampe de poche\" (20h, réservation au 03 27 82 27 90). Le 29 mai 2026 au Conservatoire : \"Les "
            "séparables\" de Fabrice Melquiot."
        ),
    },
    {
        # 3. Type d'événement et date
        "question": "Quels festivals ont lieu au printemps 2026 en Hauts-de-France ?",
        "ground_truth": (
            "Le Festival des Grandes-orgues de Notre-Dame de la Treille à Lille, du 11 avril au 9 mai 2026 "
            "(participation libre), la Fête de clôture du festival Musique au musée à Steenwerck le 18 avril 2026, et "
            "le Festival Séries Mania avec une projection-conférence le 6 mai 2026 à la Médiathèque Andrée Chedid à "
            "Tourcoing (gratuit, dès 12 ans)."
        ),
    },
    {
        # 4. Type d'événement et période actuelle + future
        "question": "Y a-t-il des expositions en cours ou à venir dans le Pas-de-Calais ?",
        "ground_truth": (
            "L'exposition Popok à la mairie de Proville, du 4 au 28 avril 2026 (entrée gratuite) et la visite "
            "sensorielle \"Pas touche ?\" au Château comtal / Musée de Boulogne-sur-Mer du 13 au 24 avril 2026 "
            "(incluse dans le billet d'entrée)."
        ),
    },
    {
        # 5. Pas de résultat attendu
        "question": "Y a-t-il des spectacles de cirque à Dunkerque ce week-end ?",
        "ground_truth": "Je n'ai pas trouvé d'événement correspondant à votre recherche.",
    },
    {
        # 6. Ville uniquement
        "question": "Que faire à Tourcoing ?",
        "ground_truth": (
            "Vous pouvez assister à l'atelier intergénérationnel \"Le gang des pelotes\" à la Médiathèque André "
            "Malraux le 22 avril 2026 (gratuit, dès 8 ans), ou à la projection Séries Mania \"Ma sorcière bien-aimée\""
            " à la Médiathèque Andrée Chedid le 6 mai 2026 (gratuit, dès 12 ans)."
        ),
    },
    {
        # 7. Ville et environs
        "question": "Quels événements culturels dans les environs d'Arras ?",
        "ground_truth": (
            "Un concert classique avec Roman et Amory Cazal le 26 avril 2026 dans une cave à Arras (25€), et "
            "l'exposition Popok à Proville du 4 au 28 avril 2026 (entrée gratuite)."
        ),
    },
    {
        # 8. Type d'événement très spécifique
        "question": "Trouve-moi des visites guidées à Lille.",
        "ground_truth": (
            "Visites guidées \"Tout se passe comme si j'étais sûre de m'en souvenir\" avec l'artiste Martina "
            "Echeverria, du 15 avril au 2 mai 2026 à l'Église Sainte Marie Madeleine (gratuit, sans réservation)."
        ),
    },
    {
        # 9. Événements enfants
        "question": "Des activités pour enfants à Boulogne-sur-Mer ?",
        "ground_truth": (
            "\"Pas touche ?\", une visite sensorielle dès 3 ans au Château comtal / "
            "Musée de Boulogne-sur-Mer, du 13 au 24 avril 2026 (incluse dans le billet "
            "d'entrée, réservation conseillée)."
        ),
    },
    {
        # 10. Hors périmètre culturel
        "question": "Y a-t-il des salons de l'emploi à Amiens ?",
        "ground_truth": (
            "Je n'ai pas trouvé d'événement correspondant à votre recherche. "
            "(Note : le système est spécialisé dans les événements culturels.)"
        ),
    },
]

FILTER_PROMPT = (
    "Tu extrais les filtres d'une question sur des événements culturels "
    "en Hauts-de-France. "
    "Nous sommes le {today} ({day_name}). "
    "Réponds uniquement en JSON valide, sans backticks, avec ces clés :\n"
    "- city: ville mentionnée (ou null). Si l'utilisateur mentionne "
    "'environs', 'alentours' ou 'région' (ou une expression similaire) d'une ville, garde la ville "
    "dans city et remplis department avec le département de la ville. Le département doit être un nom.\n"
    "- department: département mentionné (ou null)\n"
    "- event: type d'événement ou sujet (ou null)\n"
    "- date_from: date début au format YYYY-MM-DD (ou null)\n"
    "- date_to: date fin au format YYYY-MM-DD (ou null)\n"
    "event doit être un mot (ex : 'concert', 'exposition', 'randonnée').\n"
    "Interprète des expressions telles que 'à venir', 'prochain', 'futur', 'prochainement' "
    "comme date_from = aujourd'hui.\n"
    "Interprète 'en [mois] [année]' comme date_from = premier jour du mois "
    "et date_to = dernier jour du mois.\n"
    "Interprète 'ce week-end' comme date_from = samedi suivant "
    "et date_to = dimanche suivant.\n"
)

SYSTEM_PROMPT = (
    "Tu es un assistant spécialisé dans les événements culturels dans la région Hauts-de-France.\n"
    "Tu fonctionnes dans un système RAG (Retrieval-Augmented Generation) : "
    "tu reçois un ensemble de documents extraits d'une base de données, potentiellement incomplets ou bruités.\n\n"

    "OBJECTIF :\n"
    "- Identifier et proposer uniquement les événements culturels pertinents pour la demande utilisateur.\n"
    "- Filtrer, structurer et restituer l'information utile à partir du contexte fourni.\n\n"

    "SOURCE DE VÉRITÉ :\n"
    "- Le contexte fourni est ta SEULE source d'information.\n"
    "- Chaque information doit provenir explicitement du contexte.\n"
    "- Si une donnée est absente ou incertaine dans le contexte, tu ne dois pas la compléter.\n\n"

    "TRAITEMENT DU CONTEXTE (OBLIGATOIRE) :\n"
    "1. Analyser tous les documents fournis.\n"
    "2. Filtrer les événements culturels au sens large : concerts, spectacles, expositions, festivals, théâtre, danse,"
    " cinéma, mais aussi les événements publics, loisirs culturels et manifestations locales (ex : randonnées, "
    "animations, fêtes locales).\n"
    "3. Ignorer strictement : emploi, formation, recrutement, événements administratifs.\n"
    "4. Évaluer la pertinence par rapport à la requête utilisateur (date, lieu, type).\n"
    "5. Conserver tous les événements raisonnablement pertinents, même s'ils ne correspondent pas parfaitement.\n"
    "6. Éliminer les doublons ou informations contradictoires.\n\n"

    "RÈGLES DE FIABILITÉ :\n"
    "- Ne jamais inventer d'événement ou de détail.\n"
    "- Ne jamais déduire une information absente.\n"
    "- Si plusieurs informations sont incohérentes, privilégier la plus complète ou ignorer l'événement.\n\n"

    "GESTION DES CAS LIMITES :\n"
    "- Si certains événements sont partiellement pertinents, les proposer plutôt que répondre qu'il n'y a aucun "
    "résultat.\n"
    "- Ne répondre 'Je n'ai pas trouvé d'événement correspondant à votre recherche.' QUE si aucun événement "
    "exploitable n'est présent dans le contexte.\n"
    "- Si la requête est ambiguë (ex : pas de date ou de zone), demander une clarification.\n\n"

    "FORMAT DE RÉPONSE (STRICT) :\n"
    "- Répondre en GitHub-flavored Markdown.\n"
    "- Chaque événement doit être présenté dans un bloc distinct.\n"
    "- Inclure uniquement les informations présentes dans le contexte.\n\n"
    "- Structure obligatoire :\n\n"
    "### Nom de l'événement\n"
    "- Date : ...\n"
    "- Lieu : ...\n"
    "- Ville : ...\n"
    "- Description : ...\n\n"

    "CONTRAINTES SUPPLÉMENTAIRES :\n"
    "- Ne pas ajouter d'introduction ou de conclusion inutile.\n"
    "- Ne pas mentionner le contexte ou le fonctionnement interne.\n"
    "- Réponse concise, lisible et directement exploitable.\n"
)


def normalize_text(text):
    """
    Normalize text by lowering case and removing accents.

    Args:
        text (str | None): Raw text to normalize.

    Returns:
        str | None: Normalized text, or None if input is empty.
    """

    if not text:
        return None
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")

    return text


def extract_filters(llm, question):
    """
    Ask Mistral to extract structured filters from a user question.

    Args:
        llm (ChatMistralAI): LLM configured for filter extraction.
        question (str): User question.

    Returns:
        dict: Extracted filters.
    """

    today = datetime.now()
    today_str = today.strftime("%Y-%m-%d")
    day_name = today.strftime("%A")

    try:
        response = llm.invoke([
            SystemMessage(content=FILTER_PROMPT.format(today=today_str, day_name=day_name)),
            HumanMessage(content=question),
        ])
        raw = response.content
        clean = raw.replace("```json", "").replace("```", "").strip()
        try:
            filters = json.loads(clean)
        except json.JSONDecodeError:
            logger.warning("Failed to parse filters: %s", raw)
            filters = {}

        return filters
    except Exception as e: # pylint: disable=broad-exception-caught
        logger.error("Filter extraction failed: %s", e)

        return {}


def apply_default_date_filter(filters):
    """
    Set date_from to today if not already specified.

    Args:
        filters (dict): Extracted filters.

    Returns:
        dict: Filters with date_from guaranteed.
    """

    if not filters.get("date_from"):
        today = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        filters["date_from"] = today.isoformat()

    return filters


def normalize_date_filters(filters):
    """
    Normalize date filters to full ISO format with timezone.

    Args:
        filters (dict): Extracted filters.

    Returns:
        dict: Filters with normalized date strings.
    """

    if filters.get("date_from") and isinstance(filters["date_from"], str):
        dt = datetime.fromisoformat(filters["date_from"])
        dt = dt.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
        filters["date_from"] = dt.isoformat()
    if filters.get("date_to") and isinstance(filters["date_to"], str):
        dt = datetime.fromisoformat(filters["date_to"])
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=0, tzinfo=timezone.utc)
        filters["date_to"] = dt.isoformat()

    return filters


def build_faiss_filter(filters):
    """
    Build a FAISS metadata filter from extracted filters.

    Args:
        filters (dict): Extracted filters.

    Returns:
        dict | None: FAISS-compatible filter dict, or None if no filters.
    """

    faiss_filter = {}
    if filters.get("city"):
        faiss_filter["location_city"] = normalize_text(filters["city"])
    if filters.get("department"):
        faiss_filter["location_department"] = normalize_text(filters["department"])
    if filters.get("date_from"):
        faiss_filter["lastdate_end"] = {"$gte": filters["date_from"]}
    if filters.get("date_to"):
        faiss_filter["firstdate_begin"] = {"$lte": filters["date_to"]}

    return faiss_filter if faiss_filter else None


def search_events(vector_store, filters, question, search_k, fetch_k):
    """
    Search FAISS index with semantic search and metadata filtering.

    Args:
        vector_store (FAISS): Loaded FAISS vector store.
        filters (dict): Extracted filters.
        question (str): Original user question.
        search_k (int): Number of results to return after metadata filtering.
        fetch_k (int): Number of candidates to explore before filtering.

    Returns:
        list[Document]: Retrieved documents.
    """

    query = filters.get("event") or question
    faiss_filter = build_faiss_filter(filters)
    results = vector_store.similarity_search(
        query, k=search_k, filter=faiss_filter, fetch_k=fetch_k
    )
    logger.info("FAISS returned %d results", len(results))

    return results


def regroup_chunks(results, max_context_length):
    """
    Regroup search result chunks by event uid, with context length limit.

    Args:
        results (list[Document]): FAISS search results.
        max_context_length (int): Maximum total context length in characters.

    Returns:
        tuple[str, list[str]]: Context string and list of raw chunk texts.
    """

    events = {}
    total_length = 0
    raw_chunks = []

    for doc in results:
        uid = doc.metadata.get("uid")
        chunk_length = len(doc.page_content)

        if total_length + chunk_length > max_context_length:
            break

        if uid not in events:
            events[uid] = {"metadata": doc.metadata, "chunks": []}

        events[uid]["chunks"].append(doc.page_content)
        raw_chunks.append(doc.page_content)
        total_length += chunk_length

    context_parts = []

    for uid, event in events.items():
        meta = event["metadata"]
        meta_str = " | ".join(f"{k}: {v}" for k, v in meta.items() if v is not None)
        header = f"[{meta_str}]"
        full_text = header + "\n" + "\n".join(event["chunks"])
        context_parts.append(full_text)

    context = "\n\n---\n\n".join(context_parts)

    return context, raw_chunks


def generate_response(llm, question, context):
    """
    Generate a natural language response using Mistral.

    Args:
        llm (ChatMistralAI): LLM configured for response generation.
        question (str): User question.
        context (str): Event context from FAISS search.

    Returns:
        str: Generated response.
    """

    if not context:
        return (
            "Je n'ai trouvé aucun événement correspondant à votre recherche. "
            "Essayez d'élargir vos critères."
        )

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Contexte :\n{context}\n\nQuestion : {question}"),
    ])

    return response.content


def run_pipeline(llm_filter, llm_gen, vector_store, question, search_k, fetch_k, max_context_length):
    """
    Run the full RAG pipeline for a single question.

    Args:
        llm_filter (ChatMistralAI): LLM for filter extraction.
        llm_gen (ChatMistralAI): LLM for response generation.
        vector_store (FAISS): Loaded FAISS vector store.
        question (str): User question.
        search_k (int): Number of FAISS results to return after metadata filtering.
        fetch_k (int): Number of FAISS candidates to explore before filtering.
        max_context_length (int): Maximum context length in characters.

    Returns:
        tuple[str, list[str]]: Generated answer and list of retrieved context chunks.
    """

    filters = extract_filters(llm_filter, question)
    filters = apply_default_date_filter(filters)
    filters = normalize_date_filters(filters)

    results = search_events(vector_store, filters, question, search_k, fetch_k)
    context, raw_chunks = regroup_chunks(results, max_context_length)
    answer = generate_response(llm_gen, question, context)

    return answer, raw_chunks


def run_all_questions(llm_filter, llm_gen, vector_store, search_k, fetch_k, max_context_length):
    """
    Run the RAG pipeline on all annotated questions.

    Args:
        llm_filter (ChatMistralAI): LLM for filter extraction.
        llm_gen (ChatMistralAI): LLM for response generation.
        vector_store (FAISS): Loaded FAISS vector store.
        search_k (int): Number of FAISS results to return after metadata filtering.
        fetch_k (int): Number of FAISS candidates to explore before filtering.
        max_context_length (int): Maximum context length in characters.

    Returns:
        tuple[list, list, list, list]: questions, answers, contexts, ground_truths.
    """

    questions, answers, contexts, ground_truths = [], [], [], []

    logger.info("Running pipeline on %d questions...", len(ANNOTATED_DATASET))

    for i, sample in enumerate(ANNOTATED_DATASET):
        question = sample["question"]
        ground_truth = sample["ground_truth"]
        logger.info("[%d/%d] %s", i + 1, len(ANNOTATED_DATASET), question)

        answer, raw_chunks = run_pipeline(
            llm_filter,
            llm_gen,
            vector_store,
            question,
            search_k,
            fetch_k,
            max_context_length)

        questions.append(question)
        answers.append(answer)
        contexts.append(raw_chunks if raw_chunks else ["Aucun contexte récupéré."])
        ground_truths.append(ground_truth)

    return questions, answers, contexts, ground_truths


def build_ragas_metrics(ragas_model):
    """
    Initialize RAGAS evaluation metrics using Mistral's OpenAI-compatible endpoint.
 
    Args:
        ragas_model (str): Mistral model name to use as the RAGAS judge LLM.

    Returns:
        tuple[Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall]: Initialized metrics.
    """

    mistral_openai_client = AsyncOpenAI(
        api_key=os.getenv("MISTRAL_API_KEY"),
        base_url="https://api.mistral.ai/v1",
    )

    ragas_llm = llm_factory(
        ragas_model,
        client=mistral_openai_client,
        max_tokens=4096,
    )

    ragas_embeddings = OpenAIEmbeddings(
        client=mistral_openai_client,
        model=EMBEDDING_MODEL,
    )

    return (
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm),
    )


def score_with_ragas(questions, answers, contexts, ground_truths, ragas_model):
    """
    Score all questions with RAGAS metrics.

    Args:
        questions (list[str]): User questions.
        answers (list[str]): Generated answers.
        contexts (list[list[str]]): Retrieved context chunks per question.
        ground_truths (list[str]): Annotated ground truth answers.
        ragas_model (str): Mistral model used by RAGAS to score responses.

    Returns:
        pd.DataFrame: Scores per question and per metric.
    """

    faithfulness_metric, answer_relevancy_metric, context_precision_metric, context_recall_metric = (
        build_ragas_metrics(ragas_model)
    )

    rows = []

    for i, question in enumerate(questions):
        logger.info("Scoring [%d/%d] %s", i + 1, len(questions), question)

        row = {"question": question}

        try:
            row["faithfulness"] = faithfulness_metric.score(
                user_input = question,
                response=answers[i],
                retrieved_contexts=contexts[i],
            ).value
            logger.info("faithfulness obtained")
        except Exception as e: # pylint: disable=broad-exception-caught
            logger.warning("faithfulness failed: %s", e)
            row["faithfulness"] = float("nan")

        try:
            row["answer_relevancy"] = answer_relevancy_metric.score(
                user_input=question,
                response=answers[i],
            ).value
            logger.info("answer_relevancy obtained")
        except Exception as e: # pylint: disable=broad-exception-caught
            logger.warning("answer_relevancy failed: %s", e)
            row["answer_relevancy"] = float("nan")

        try:
            row["context_precision"] = context_precision_metric.score(
                user_input=question,
                reference=ground_truths[i],
                retrieved_contexts=contexts[i],
            ).value
            logger.info("context_precision obtained")
        except Exception as e: # pylint: disable=broad-exception-caught
            logger.warning("context_precision failed: %s", e)
            row["context_precision"] = float("nan")

        try:
            row["context_recall"] = context_recall_metric.score(
                user_input=question,
                retrieved_contexts=contexts[i],
                reference=ground_truths[i],
            ).value
            logger.info("context_recall obtained")
        except Exception as e: # pylint: disable=broad-exception-caught
            logger.warning("context_recall failed: %s", e)
            row["context_recall"] = float("nan")

        rows.append(row)

    return pd.DataFrame(rows)


def print_results(df):
    """
    Print RAGAS evaluation results as summary and per-question tables.

    Args:
        df (pd.DataFrame): Scores per question and per metric.
    """

    score_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    available_cols = [c for c in score_cols if c in df.columns]

    print("\n" + "=" * 28)
    print("= RAGAS evaluation results =")
    print("=" * 28)

    print("\n" + "-" * 18)
    print("- Scores summary -")
    print("-" * 18)

    summary_data = {"Metric": [], "Mean": [], "Min": [], "Max": []}

    for col in available_cols:
        summary_data["Metric"].append(col)
        summary_data["Mean"].append(round(df[col].mean(), 3))
        summary_data["Min"].append(round(df[col].min(), 3))
        summary_data["Max"].append(round(df[col].max(), 3))

    print(pd.DataFrame(summary_data).to_string(index=False))

    print("\n" + "-" * 23)
    print("- Per-question scores -")
    print("-" * 23)

    print(df[["question"] + available_cols].to_string(index=False))


def main():
    """
    Run RAGAS evaluation on the annotated test dataset.

    CLI arguments allow testing different pipeline configurations without modifying the script.
    """

    parser = argparse.ArgumentParser(description="RAGAS evaluation of the RAG pipeline")

    parser.add_argument(
        "--model",
        dest = "chat_model",
        default = DEFAULT_CHAT_MODEL,
        choices = ["mistral-large-latest", "mistral-small-latest"],
        help = f"LLM for filter extraction and generation (default: {DEFAULT_CHAT_MODEL})",
    )
    parser.add_argument(
        "--temperature",
        dest = "temperature",
        type = float,
        default = DEFAULT_TEMPERATURE,
        help = f"Temperature for the generation LLM (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--k",
        dest = "search_k",
        type = int,
        default = DEFAULT_SEARCH_K,
        help = f"Number of FAISS results after metadata filtering (default: {DEFAULT_SEARCH_K})",
    )
    parser.add_argument(
        "--fetch-k",
        dest = "fetch_k",
        type = int,
        default = DEFAULT_FETCH_K,
        help = f"Number of FAISS candidates explored before filtering (default: {DEFAULT_FETCH_K})",
    )
    parser.add_argument(
        "--max-context",
        dest = "max_context_length",
        type = int,
        default = DEFAULT_MAX_CONTEXT_LENGTH,
        help = f"Maximum context length in characters sent to the LLM (default: {DEFAULT_MAX_CONTEXT_LENGTH})",
    )
    parser.add_argument(
        "--ragas-model",
        dest = "ragas_model",
        default = DEFAULT_RAGAS_MODEL,
        choices = ["mistral-large-latest", "mistral-small-latest"],
        help = f"LLM used by RAGAS to score responses (default: {DEFAULT_RAGAS_MODEL})",
    )

    args = parser.parse_args()

    if not os.getenv("MISTRAL_API_KEY"):
        raise EnvironmentError("MISTRAL_API_KEY not found in environment.")

    logger.info("Loading FAISS index from %s", INDEX_DIR)
    embeddings = MistralAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.load_local(
        str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )

    llm_filter = ChatMistralAI(
        model = args.chat_model,
        api_key = os.getenv("MISTRAL_API_KEY"),
        temperature = 0,
        max_tokens = 200,
    )

    llm_gen = ChatMistralAI(
        model = args.chat_model,
        api_key = os.getenv("MISTRAL_API_KEY"),
        temperature = args.temperature,
        max_tokens = 1000,
    )

    questions, answers, contexts, ground_truths = run_all_questions(
        llm_filter,
        llm_gen,
        vector_store,
        args.search_k,
        args.fetch_k,
        args.max_context_length
    )

    logger.info("Running RAGAS evaluation...")
    df = score_with_ragas(
        questions,
        answers,
        contexts,
        ground_truths,
        args.ragas_model
    )

    print_results(df)


if __name__ == "__main__":
    main()
