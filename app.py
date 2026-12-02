"""
TP RAG — Question 26 : modification du texte de l’interface (redéploiement GitHub).
Lancer depuis le dossier du projet : python -m streamlit run app.py
"""

import os
import streamlit as st

# Question 25 : transférer les secrets Streamlit vers les variables
# d'environnement AVANT l'importation de main.py.
# Sur le PC, si aucun secrets.toml n'existe, main.py lira le fichier .env.
try:
    for nom in ("OPENAI_API_KEY", "MISTRAL_API_KEY", "LLM_PROVIDER",
                "CHAT_MODEL", "EMBEDDING_MODEL"):
        if nom in st.secrets and st.secrets[nom]:
            os.environ[nom] = str(st.secrets[nom])
except FileNotFoundError:
    # Mode local : pas de fichier .streamlit/secrets.toml.
    pass

from main import get_retriever, rag_answer


st.set_page_config(
    page_title="Chatbot RAG — IA générative",
    page_icon="💬",
    layout="centered",
)

st.title("Chatbot RAG — IA générative")
st.caption("Explorez l’intelligence artificielle générative avec notre chatbot RAG !")


# Charger le retriever une seule fois par session serveur.
@st.cache_resource
def charger_retriever():
    return get_retriever()


with st.spinner("Connexion à la base documentaire..."):
    try:
        retriever = charger_retriever()
    except Exception:
        st.error(
            "Impossible d'initialiser le RAG. Vérifiez la clé API autorisée "
            "et les crédits API dans Streamlit > Settings > Secrets. "
            "Vous pouvez consulter les logs de l'application."
        )
        st.stop()



# L'historique survit aux réexécutions du script par Streamlit.
if "messages" not in st.session_state:
    st.session_state.messages = []


def afficher_sources(sources):
    """Afficher les pages Wikipédia uniques en liens cliquables."""
    if not sources:
        return

    st.markdown("**Sources :**")
    for source in sources:
        st.markdown(f"- [{source['title']}]({source['url']})")


def preparer_sources(docs):
    """Extraire les sources des chunks, sans doublons."""
    sources = []
    urls_vues = set()

    for doc in docs:
        url = doc.metadata.get("source", "")
        if url and url not in urls_vues:
            urls_vues.add(url)
            sources.append({
                "title": doc.metadata.get("title", "Wikipédia"),
                "url": url,
            })

    return sources


def preparer_passages(docs):
    """Conserver les textes et métadonnées des chunks pour l'historique."""
    return [
        {
            "title": doc.metadata.get("title", "Source inconnue"),
            "url": doc.metadata.get("source", ""),
            "content": doc.page_content,
        }
        for doc in docs
    ]


def afficher_passages(passages):
    """Question 20 : expander avec TOUS les chunks de la réponse."""
    if not passages:
        return

    with st.expander(f"Passages récupérés ({len(passages)})", expanded=False):
        for i, passage in enumerate(passages, start=1):
            st.markdown(f"**Passage {i} — {passage['title']}**")
            if passage["url"]:
                st.markdown(f"[Consulter la source]({passage['url']})")
            st.write(passage["content"])
            if i < len(passages):
                st.divider()


# Réafficher toutes les réponses précédentes avec LEURS passages.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            afficher_sources(message.get("sources", []))
            afficher_passages(message.get("passages", []))


question = st.chat_input("Posez votre question sur l'IA générative...")

if question:
    # Ajouter et afficher la nouvelle question.
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche et génération de la réponse..."):
            try:
                # Le retriever en cache n'est pas reconstruit.
                reponse, docs = rag_answer(
                    question,
                    retriever=retriever,
                    stream=False,
                )
            except Exception as erreur:
                st.error(f"Impossible de générer une réponse : {erreur}")
            else:
                sources = preparer_sources(docs)
                passages = preparer_passages(docs)

                st.markdown(reponse)
                afficher_sources(sources)
                afficher_passages(passages)

                # Stocker les passages POUR CETTE réponse, et pas les suivants.
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": reponse,
                    "sources": sources,
                    "passages": passages,
                })
