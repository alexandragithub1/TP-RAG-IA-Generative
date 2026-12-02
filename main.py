"""
TP : Chatbot basé sur un RAG (Retrieval-Augmented Generation)
Correction Streamlit Cloud : ajout d'un corpus local de secours.
"""

import os
import time
import requests
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# --- Configuration (fournie) -----------------------------------------------------
PROVIDER = os.getenv("LLM_PROVIDER") or ("openai" if os.getenv("OPENAI_API_KEY") else "mistral")
PROVIDER = PROVIDER.strip().lower()
DEFAULT_MODELS = {
    "openai": ("gpt-4.1-mini", "text-embedding-3-small"),
    "mistral": ("mistral-small-latest", "mistral-embed"),
}
if PROVIDER not in DEFAULT_MODELS:
    raise ValueError(f"LLM_PROVIDER inconnu : '{PROVIDER}' (attendu : openai ou mistral)")
CHAT_MODEL = os.getenv("CHAT_MODEL", DEFAULT_MODELS[PROVIDER][0])
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_MODELS[PROVIDER][1])
PERSIST_DIR = os.getenv("CHROMA_DIR", f"chroma_db_{PROVIDER}")

PAGES = [
    "Intelligence_artificielle_générative",
    "Transformeur_génératif_préentraîné",
    "Google_Gemini",
    "Grand_modèle_de_langage",
    "ChatGPT",
    "LLaMA",
    "Réseaux_antagonistes_génératifs",
    "Apprentissage_auto-supervisé",
    "Apprentissage_par_renforcement",
    "DALL-E",
    "Midjourney",
    "Stable_Diffusion",
]


# --- Modèles (fournis) -----------------------------------------------------------
def get_embeddings():
    """Renvoie le modèle d'embeddings du fournisseur choisi."""
    if PROVIDER == "mistral":
        from langchain_mistralai import MistralAIEmbeddings
        from tokenizers import Regex, Tokenizer, models, pre_tokenizers

        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
        return MistralAIEmbeddings(
            model=EMBEDDING_MODEL,
            tokenizer=tokenizer,
            max_retries=10,
            wait_time=5,
        )
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def get_llm():
    """Renvoie le modèle de chat du fournisseur choisi."""
    if PROVIDER == "mistral":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=CHAT_MODEL, temperature=0, max_retries=5)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=CHAT_MODEL)


def get_wikipedia_page(title: str):
    """Récupère le texte brut d'une page Wikipédia."""
    url = "https://fr.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": True,
        "redirects": 1,
    }
    headers = {"User-Agent": "RAG_project/0.0.1"}

    response = requests.get(url, params=params, headers=headers, timeout=30)
    response.raise_for_status()
    data = response.json()

    page = next(iter(data["query"]["pages"].values()))
    return page["extract"] if "extract" in page else None


def load_documents():
    """Charge d'abord les fiches locales, sinon l'API Wikipédia.

    Les fiches locales sont des résumés pédagogiques de secours,
    pas les articles Wikipédia intégraux.
    """
    import json
    from pathlib import Path

    corpus = Path(__file__).with_name("corpus_secours.json")
    if corpus.is_file():
        data = json.loads(corpus.read_text(encoding="utf-8"))
        documents = [
            Document(
                page_content=item["content"],
                metadata={
                    "title": item["title"],
                    "source": item["source"],
                    "corpus": "fiche-synthese-de-secours",
                },
            )
            for item in data if item.get("content", "").strip()
        ]
        if documents:
            print(f"Corpus local de secours : {len(documents)} fiches chargées.")
            return documents

    documents = []

    for titre in PAGES:
        try:
            texte = get_wikipedia_page(titre)

            if not texte or not texte.strip():
                print(f"Page vide ignorée : {titre}")
                continue

            document = Document(
                page_content=texte,
                metadata={
                    "title": titre.replace("_", " "),
                    "source": f"https://fr.wikipedia.org/wiki/{titre}",
                },
            )
            documents.append(document)
            print(f"Page chargée : {titre}")

        except requests.RequestException as erreur:
            print(f"Erreur pour {titre} : {erreur}")
            if (
                isinstance(erreur, requests.HTTPError)
                and erreur.response is not None
                and erreur.response.status_code == 429
            ):
                print("Wikipédia limite les requêtes. Arrêt temporaire.")
                break
        finally:
            time.sleep(3)

    return documents


# --- Question 7 : découpage en chunks --------------------------------------------
def split_into_chunks(documents):
    """Découpe les documents en chunks de 1000 caractères, avec overlap de 200."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    return chunks


# --- Questions 11 et 12 : indexation Chroma et réutilisation de la base ---------
def get_retriever():
    """
    Renvoie un retriever qui retourne les 4 chunks les plus proches.
    Si une base Chroma contient deja des chunks, elle est reutilisee
    sans telecharger Wikipedia ni recalculer les embeddings.
    """
    # Ouvrir la meme collection, stockee dans le dossier PERSIST_DIR
    vectorstore = Chroma(
        collection_name="wikipedia_rag",
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
    )

    # Question 12 : regarder si la base est deja remplie
    nombre_chunks = vectorstore._collection.count()

    if nombre_chunks > 0:
        print(f"Base Chroma existante : {nombre_chunks} chunks deja indexes.")
        print("Reutilisation de la base : aucun embedding de document recalcule.")
    else:
        print("Base Chroma vide : creation de l'index...")

        # Question 11 : charger les pages Wikipedia et les decouper
        documents = load_documents()
        if not documents:
            raise RuntimeError(
                "Aucune page Wikipedia telechargee. "
                "Reessayez lorsque la limitation HTTP 429 sera levee."
            )

        chunks = split_into_chunks(documents)
        print(f"Documents charges : {len(documents)} / {len(PAGES)}")
        print(f"Chunks crees : {len(chunks)}")

        # Calculer puis stocker les embeddings une seule fois
        vectorstore.add_documents(chunks)
        print(f"Chunks indexes dans Chroma : {vectorstore._collection.count()}")

    # Retrouver les 4 passages les plus similaires a chaque question
    return vectorstore.as_retriever(search_kwargs={"k": 4})


# --- Question 13 : construire le contexte du RAG -------------------------------
def format_docs(docs):
    """Concatène les chunks avec leurs titres et des séparateurs lisibles."""
    passages = []

    for doc in docs:
        titre = doc.metadata.get("title", "Source inconnue")
        contenu = doc.page_content
        passages.append(f"Titre de la page : {titre}\n{contenu}")

    return "\n\n" + ("\n\n" + "-" * 50 + "\n\n").join(passages)



# --- Question 14 : construire le prompt du RAG -------------------------------
def get_prompt():
    """Construit un prompt avec un contexte documentaire et une question."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            "Tu es un assistant spécialisé dans l'intelligence artificielle générative. "
            "Réponds toujours en français en t'appuyant uniquement sur les "
            "informations présentes dans le contexte fourni. "
            "N'invente pas d'informations. Si le contexte ne permet pas de "
            "répondre à la question, indique clairement : "
            "'Je ne sais pas à partir des documents fournis.'\n\n"
            "Contexte documentaire :\n{context}"
        ),
        ("human", "{question}"),
    ])

# --- Question 15 : recherche, génération, streaming et sources -----------------
def rag_answer(query, retriever=None, stream=True):
    """
    Répond à une question à partir des documents Wikipédia.

    - Lance la recherche des 4 passages les plus proches.
    - Prépare le contexte et appelle le LLM avec une chaîne LangChain.
    - Affiche la réponse progressivement si stream=True.
    - Affiche des URL uniques, dans leur ordre d'apparition.
    - Retourne (réponse, documents), utilisable ensuite dans Streamlit.

    Le retriever peut être fourni pour ne pas le recréer à chaque question.
    """
    if retriever is None:
        retriever = get_retriever()

    # a) Chercher les passages utiles dans la base vectorielle
    docs = retriever.invoke(query)
    contexte = format_docs(docs)

    # b) Construire la chaîne : prompt -> LLM -> texte
    prompt = get_prompt()
    llm = get_llm()
    chain = prompt | llm | StrOutputParser()
    donnees = {"context": contexte, "question": query}

    # c) Générer la réponse en streaming dans le terminal
    if stream:
        morceaux = []
        print("Réponse :")
        for token in chain.stream(donnees):
            print(token, end="", flush=True)
            morceaux.append(token)
        reponse = "".join(morceaux)
        print()  # Saut de ligne après le streaming
    else:
        # Utile pour la future interface Streamlit
        reponse = chain.invoke(donnees)

    # d) Afficher les sources sans doublons, dans le même ordre
    sources = list(dict.fromkeys(
        doc.metadata.get("source", "") for doc in docs
        if doc.metadata.get("source")
    ))

    if stream:
        print("\nSources :")
        if sources:
            for url in sources:
                print(f"- {url}")
        else:
            print("Aucune source retrouvée.")

    # e) Renvoyer réponse et documents (pour Streamlit à la question 19)
    return reponse, docs


if __name__ == "__main__":
    print(f"Fournisseur : {PROVIDER} (chat : {CHAT_MODEL}, embeddings : {EMBEDDING_MODEL})")
    print("Building retriever...")
    retriever = get_retriever()

    try:
        while True:
            print("-" * 50)
            print("Posez une question :")
            question = input("> ")
            print()
            rag_answer(question, retriever=retriever)
            print("\n")
    except (KeyboardInterrupt, EOFError):
        print("\nExiting...")
