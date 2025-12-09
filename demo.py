"""
Streamlit Demo for BiLSTM-CRF NER Model
Run with: streamlit run demo.py
"""

import streamlit as st
import torch
import yaml
from pathlib import Path

from src.utils.vocab import Vocabulary, LabelVocabulary
from src.models.bilstm_crf import BiLSTMCRF


@st.cache_resource
def load_model_and_vocab():
    """Load model and vocabularies (cached)."""
    # Load config
    config_path = "config/config_test.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load vocabularies
    word_vocab = Vocabulary.load("artifacts/vocab_word.pkl")
    label_vocab = LabelVocabulary.load("artifacts/vocab_label.pkl")

    # Initialize model
    model = BiLSTMCRF(
        vocab_size=len(word_vocab),
        num_tags=len(label_vocab),
        embedding_dim=config['model']['embedding_dim'],
        hidden_size=config['model']['hidden_size'],
        num_layers=config['model']['num_layers'],
        dropout=config['model']['dropout'],
        pad_idx=word_vocab.pad_idx,
        use_char_features=config['model']['use_char_features']
    )

    # Load checkpoint
    checkpoint = torch.load("artifacts/best_model.pt", map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, word_vocab, label_vocab, checkpoint.get('best_f1', 0)


def predict_entities(text, model, word_vocab, label_vocab):
    """Run NER prediction on input text."""
    # Simple tokenization
    tokens = text.replace(',', ' ,').replace('.', ' .').replace('(', ' (').replace(')', ' )').split()

    if not tokens:
        return [], []

    # Convert to IDs
    token_ids = [word_vocab.get(t, word_vocab.unk_idx) for t in tokens]

    # Create tensor
    token_tensor = torch.tensor([token_ids], dtype=torch.long)
    mask = torch.ones(1, len(tokens), dtype=torch.bool)

    # Predict
    with torch.no_grad():
        pred_ids = model.predict(token_tensor, mask)[0]

    # Decode tags
    pred_tags = label_vocab.decode(pred_ids)

    return tokens, pred_tags


def highlight_entities(tokens, tags):
    """Create highlighted HTML for entities."""
    html_parts = []

    colors = {
        'Chemical': '#90EE90',  # Light green
        'Disease': '#FFB6C1',   # Light pink
    }

    i = 0
    while i < len(tokens):
        tag = tags[i]

        if tag.startswith('B-'):
            entity_type = tag[2:]
            color = colors.get(entity_type, '#FFFF00')

            # Collect full entity
            entity_tokens = [tokens[i]]
            j = i + 1
            while j < len(tags) and tags[j] == f'I-{entity_type}':
                entity_tokens.append(tokens[j])
                j += 1

            entity_text = ' '.join(entity_tokens)
            html_parts.append(
                f'<span style="background-color: {color}; padding: 2px 6px; '
                f'border-radius: 4px; margin: 2px;">'
                f'<b>{entity_text}</b> '
                f'<small style="color: #666;">({entity_type})</small></span>'
            )
            i = j
        else:
            html_parts.append(tokens[i])
            i += 1

    return ' '.join(html_parts)


def main():
    st.set_page_config(
        page_title="Biomedical NER Demo",
        page_icon="🔬",
        layout="wide"
    )

    st.title("🔬 Biomedical Named Entity Recognition")
    st.markdown("### BiLSTM-CRF Model for Chemical & Disease Detection")

    # Sidebar
    st.sidebar.header("About")
    st.sidebar.markdown("""
    **Model:** BiLSTM-CRF

    **Task:** Extract biomedical entities from text

    **Entity Types:**
    - 🟢 **Chemical** (drugs, compounds)
    - 🔴 **Disease** (conditions, symptoms)

    **Architecture:**
    - Word Embeddings
    - Bidirectional LSTM
    - CRF Layer (from scratch)
    """)

    # Load model
    try:
        model, word_vocab, label_vocab, best_f1 = load_model_and_vocab()
        st.sidebar.success(f"Model loaded! (F1: {best_f1:.2%})")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Make sure you've trained the model first:\n`python -m src.training.train --config config/config_test.yaml --model bilstm_crf`")
        return

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Text")

        # Example texts
        examples = [
            "Aspirin is commonly used to treat headaches and reduce fever.",
            "Metformin is the first-line treatment for type 2 diabetes mellitus.",
            "Patients with pneumonia were treated with amoxicillin and azithromycin.",
            "The study found that ibuprofen can cause gastrointestinal bleeding.",
            "Parkinson disease patients showed improvement after taking levodopa.",
        ]

        selected_example = st.selectbox("Try an example:", ["Custom input..."] + examples)

        if selected_example == "Custom input...":
            text = st.text_area(
                "Enter biomedical text:",
                height=150,
                placeholder="Enter text about diseases and chemicals..."
            )
        else:
            text = st.text_area("Enter biomedical text:", value=selected_example, height=150)

        analyze_btn = st.button("🔍 Analyze Text", type="primary", use_container_width=True)

    with col2:
        st.subheader("Extracted Entities")

        if analyze_btn and text:
            tokens, tags = predict_entities(text, model, word_vocab, label_vocab)

            if tokens:
                # Highlighted text
                html = highlight_entities(tokens, tags)
                st.markdown(f"<div style='font-size: 18px; line-height: 2;'>{html}</div>",
                           unsafe_allow_html=True)

                st.markdown("---")

                # Entity list
                chemicals = []
                diseases = []

                i = 0
                while i < len(tokens):
                    if tags[i].startswith('B-'):
                        entity_type = tags[i][2:]
                        entity_tokens = [tokens[i]]
                        j = i + 1
                        while j < len(tags) and tags[j] == f'I-{entity_type}':
                            entity_tokens.append(tokens[j])
                            j += 1

                        entity_text = ' '.join(entity_tokens)
                        if entity_type == 'Chemical':
                            chemicals.append(entity_text)
                        else:
                            diseases.append(entity_text)
                        i = j
                    else:
                        i += 1

                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**🟢 Chemicals:**")
                    if chemicals:
                        for c in chemicals:
                            st.markdown(f"- {c}")
                    else:
                        st.markdown("_None found_")

                with col_b:
                    st.markdown("**🔴 Diseases:**")
                    if diseases:
                        for d in diseases:
                            st.markdown(f"- {d}")
                    else:
                        st.markdown("_None found_")

                # Token-level details
                with st.expander("See token-level predictions"):
                    for token, tag in zip(tokens, tags):
                        if tag != 'O':
                            st.markdown(f"`{token}` → **{tag}**")
                        else:
                            st.markdown(f"`{token}` → {tag}")

    # Footer
    st.markdown("---")
    st.markdown(
        "<center><small>BiLSTM-CRF NER | Trained on BC5CDR Dataset | "
        "PyTorch Implementation</small></center>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
