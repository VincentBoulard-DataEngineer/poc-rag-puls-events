"""
Chatbot for cultural event recommendations in Hauts-de-France.

Uses a RAG approach with metadata filter extraction:
1. Extract structured filters from the user's question (Mistral LLM)
2. Search FAISS index with semantic search + metadata filtering
3. Regroup chunks by event uid
4. Generate a natural language response (Mistral LLM)
"""

import json
import logging
import os
import unicodedata
import time
from datetime import datetime, timezone
from pathlib import Path
import locale
import httpx

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

INDEX_DIR = Path("data/faiss_index")
EMBEDDING_MODEL = "mistral-embed"

CHAT_MODEL = "mistral-large-latest"
SEARCH_K = 5
MAX_CONTEXT_LENGTH = 6000

LOG_DIR = Path("data/logs")

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level = logging.DEBUG,
    format = "%(asctime)s %(levelname)s: %(message)s",
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(f"{LOG_DIR}/chatbot.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

locale.setlocale(locale.LC_TIME, "fr_FR.UTF-8")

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
    "tu reçois un ensemble de documents extraits d’une base de données, potentiellement incomplets ou bruités.\n\n"

    "OBJECTIF :\n"
    "- Identifier et proposer uniquement les événements culturels pertinents pour la demande utilisateur.\n"
    "- Filtrer, structurer et restituer l’information utile à partir du contexte fourni.\n\n"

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
    "5. Conserver tous les événements raisonnablement pertinents, même s’ils ne correspondent pas parfaitement.\n"
    "6. Éliminer les doublons ou informations contradictoires.\n\n"

    "RÈGLES DE FIABILITÉ :\n"
    "- Ne jamais inventer d’événement ou de détail.\n"
    "- Ne jamais déduire une information absente.\n"
    "- Si plusieurs informations sont incohérentes, privilégier la plus complète ou ignorer l’événement.\n\n"

    "GESTION DES CAS LIMITES :\n"
    "- Si certains événements sont partiellement pertinents, les proposer plutôt que répondre qu’il n’y a aucun "
    "résultat.\n"
    "- Ne répondre 'Je n'ai pas trouvé d'événement correspondant à votre recherche.' QUE si aucun événement "
    "exploitable n’est présent dans le contexte.\n"
    "- Si la requête est ambiguë (ex : pas de date ou de zone), demander une clarification.\n\n"

    "FORMAT DE RÉPONSE (STRICT) :\n"
    "- Répondre en GitHub-flavored Markdown.\n"
    "- Chaque événement doit être présenté dans un bloc distinct.\n"
    "- Inclure uniquement les informations présentes dans le contexte.\n\n"
    "- Structure obligatoire :\n\n"
    "### Nom de l’événement\n"
    "- Date : ...\n"
    "- Lieu : ...\n"
    "- Ville : ...\n"
    "- Description : ...\n\n"

    "CONTRAINTES SUPPLÉMENTAIRES :\n"
    "- Ne pas ajouter d’introduction ou de conclusion inutile.\n"
    "- Ne pas mentionner le contexte ou le fonctionnement interne.\n"
    "- Réponse concise, lisible et directement exploitable.\n"
)


@st.cache_resource
def load_vector_store():
    """
    Load FAISS index from disk.

    Returns:
        FAISS: Loaded FAISS vector store.
    """

    embeddings = MistralAIEmbeddings(model=EMBEDDING_MODEL)

    return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


@st.cache_resource
def load_mistral_clients():
    """
    Initialize Mistral LLM clients via LangChain.

    Returns:
        dict: Initialized Mistral LLM clients.
    """

    return {
        "filter": ChatMistralAI(
            model=CHAT_MODEL,
            api_key=os.getenv("MISTRAL_API_KEY"),
            temperature=0,
            max_tokens=200,
        ),
        "generation": ChatMistralAI(
            model=CHAT_MODEL,
            api_key=os.getenv("MISTRAL_API_KEY"),
            temperature=0.2,
            max_tokens=2000,
        )
    }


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

    Ensures date_from starts at 00:00:00 UTC and date_to ends
    at 23:59:59 UTC.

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


def extract_filters(llm, question):
    """
    Ask Mistral to extract structured filters from a user question.

    Args:
        llm (ChatMistralAI): Mistral API client.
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

        logger.info("Extracted filters: %s", filters)
        return filters

    except Exception as e: # pylint: disable=broad-exception-caught
        logger.error("Filter extraction failed (LLM call): %s", e)
        return {}


def build_faiss_filter(filters):
    """
    Build a FAISS metadata filter from extracted filters.

    Args:
        filters (dict): Extracted filters from the LLM.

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

    logger.info("Built FAISS filter: %s", faiss_filter)

    return faiss_filter if faiss_filter else None


def search_events(vector_store, filters, question):
    """
    Search FAISS index with semantic search and metadata filtering.

    Args:
        vector_store: FAISS vector store.
        filters (dict): Extracted filters.
        question (str): Original user question.

    Returns:
        list: List of result documents.
    """

    query = filters.get("event") or question
    faiss_filter = build_faiss_filter(filters)

    logger.info("Running FAISS search: query=%s | filter=%s", query, faiss_filter)

    results = vector_store.similarity_search(
        query, k = SEARCH_K, filter = faiss_filter, fetch_k = 500
    )

    logger.info("FAISS results=%d", len(results))

    if results:
        logger.info(
            "FAISS sample metadata: %s",
            [
                {
                    "uid": doc.metadata.get("uid"),
                    "city": doc.metadata.get("location_city"),
                    "dept": doc.metadata.get("location_department"),
                    "begin": doc.metadata.get("firstdate_begin"),
                    "end": doc.metadata.get("lastdate_end"),
                }
                for doc in results[:5]
            ],
        )

    return results


def regroup_chunks(results):
    """
    Regroup search result chunks by event uid, with context length limit.

    Args:
        results (list): List of LangChain Documents.

    Returns:
        str: Reconstructed context with events separated by dividers.
    """

    events = {}
    total_length = 0

    for doc in results:
        uid = doc.metadata.get("uid")
        chunk_length = len(doc.page_content)

        if total_length + chunk_length > MAX_CONTEXT_LENGTH:
            logger.info("Context limit reached (%d chars)", total_length)
            break

        if uid not in events:
            events[uid] = {"metadata": doc.metadata, "chunks": []}

        events[uid]["chunks"].append(doc.page_content)
        total_length += chunk_length

    context_parts = []

    for uid, event in events.items():
        meta = event["metadata"]
        meta_str = " | ".join(f"{k}: {v}" for k, v in meta.items() if v is not None)
        header = f"[{meta_str}]"
        full_text = header + "\n" + "\n".join(event["chunks"])
        context_parts.append(full_text)

    context = "\n\n---\n\n".join(context_parts)

    logger.info("Regrouped context length=%d chars", len(context))
    logger.debug("Regrouped context preview:\n%s", context[:500])

    return context


def process_filters(llm_filter, question):
    """
    Extract and normalize filters from user question.

    Args:
        llm_filter (ChatMistralAI): LLM configured for filter extraction.
        question (str): User question.

    Returns:
        dict: Normalized filters.
    """

    filters = extract_filters(llm_filter, question)
    filters = apply_default_date_filter(filters)
    filters = normalize_date_filters(filters)

    return filters


def retrieve_context(vector_store, filters, question):
    """
    Search FAISS and regroup chunks into a context string.

    Args:
        vector_store: FAISS vector store.
        filters (dict): Extracted filters.
        question (str): User question.

    Returns:
        str: Reconstructed context for the LLM.
    """

    results = search_events(vector_store, filters, question)

    return regroup_chunks(results)


def stream_response(llm, context, question, content_placeholder, max_retries=3):
    """
    Stream LLM response with retry on transient errors.

    Args:
        llm (ChatMistralAI): LLM configured for response generation.
        context (str): Event context from FAISS search.
        question (str): User question.
        content_placeholder: Streamlit empty placeholder for streaming.
        max_retries (int): Maximum number of retry attempts.

    Returns:
        str: Full generated response.
    """

    if not context:
        response = (
            "Je n'ai trouvé aucun événement correspondant à votre recherche. "
            "Essayez d'élargir vos critères."
        )
        content_placeholder.markdown(response)

        return response

    for attempt in range(max_retries):
        try:
            full_response = ""
            for chunk in llm.stream([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=f"Contexte :\n{context}\n\nQuestion : {question}"
                ),
            ]):
                if chunk.content:
                    full_response += chunk.content
                    content_placeholder.markdown(full_response)

            return full_response

        except (httpx.HTTPStatusError, httpx.RemoteProtocolError) as e:
            logger.warning(
                "Mistral API error (attempt %d/%d): %s",
                attempt + 1, max_retries, e,
            )
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue

            error_msg = (
                "Une erreur temporaire est survenue (API indisponible). "
                "Merci de réessayer dans quelques instants."
            )
            content_placeholder.markdown(error_msg)

            return error_msg


def main():
    """
    Streamlit chatbot interface.
    """

    if not os.getenv("MISTRAL_API_KEY"):
        st.error("MISTRAL_API_KEY not found in environment variables")
        st.info("Veuillez configurer votre clé API Mistral dans un fichier .env")
        st.stop()

    st.set_page_config(
        page_title = "Puls-Events Chatbot",
        page_icon = "✨",
    )

    st.title("✨ Puls-Events Chatbot")
    st.caption("Découvrez les événements culturels en Hauts-de-France")

    # Load resources
    vector_store = load_vector_store()
    clients = load_mistral_clients()
    llm_filter = clients["filter"]
    llm_gen = clients["generation"]

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "is_processing" not in st.session_state:
        st.session_state.is_processing = False

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if not st.session_state.is_processing:
        question = st.chat_input("Posez votre question sur les événements...")
    else:
        question = None

    # User input
    if question:
        st.session_state.is_processing = True

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # Display user message
        with st.chat_message("user"):
            st.markdown(question)


        # Process question
        with st.chat_message("assistant"):
            status = st.empty()
            content = st.empty()

            status.html(
                "<p style='color: #6c757d;'>Si tu poses la question, c'est que la réponse est en toi... "
                "mais je vais quand même chercher.</p>"
            )
            filters = process_filters(llm_filter, question)

            status.html(
                "<p style='color: #6c757d;'>Je suis aware de 20 000 événements... c'est beautiful.</p>"
            )
            context = retrieve_context(vector_store, filters, question)

            logger.info("Regrouped context length=%d chars", len(context))
            logger.debug("Regrouped context preview:\n%s", context[:500])

            status.html(
                "<p style='color: #6c757d;'>L'IA c'est comme un aigle... ça arrive quand tu t'y attends pas.</p>"
            )

            status.empty()

            answer = stream_response(llm_gen, context, question, content)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        st.session_state.is_processing = False

        st.rerun()

if __name__ == "__main__":
    main()
