import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Transformers Migration Assistant",
    page_icon="🔄",
    layout="centered"
)

API_URL = os.getenv("MIGRATION_API_URL", "").rstrip("/")
API_KEY = os.getenv("MIGRATION_API_KEY", "")

st.title("Transformers Migration Assistant")
st.write(
    "Documentation-grounded guidance for migrating "
    "Hugging Face Transformers APIs."
)

st.info("Currently supported: **v4.40.2 → v5**")

live_tab, results_tab = st.tabs([
    "Live Assistant",
    "Saved Benchmark Results"
])

with live_tab:
    st.write(
        "Ask a question, paste Python code, or provide **both**."
    )

    with st.form("migration"):
        question = st.text_area(
            "Your question (optional)",
            placeholder=(
                "What needs to change to make this code work in v5?"
            ),
            height=95
        )

        code = st.text_area(
            "Python code (optional)",
            placeholder=(
                "from transformers import Trainer\n"
                "trainer = Trainer(model=model, tokenizer=tokenizer)"
            ),
            height=200
        )

        submitted = st.form_submit_button(
            "Analyze Migration",
            type="primary"
        )

    if submitted:
        st.session_state.pop("migration_result", None)

        if not question.strip() and not code.strip():
            st.warning("Enter a question, Python code, or both.")

        elif not API_URL or not API_KEY:
            st.error(
                "Set MIGRATION_API_URL and MIGRATION_API_KEY "
                "in your Terminal first."
            )

        else:
            with st.spinner(
                "Retrieving documentation and generating guidance..."
            ):
                try:
                    response = requests.post(
                        f"{API_URL}/analyze",
                        headers={
                            "X-API-Key": API_KEY,
                            "ngrok-skip-browser-warning": "true"
                        },
                        json={
                            "question": question,
                            "code": code,
                            "from_version": "v4.40.2",
                            "to_version": "v5"
                        },
                        timeout=300
                    )

                    data = response.json()

                    if not response.ok:
                        st.error(
                            data.get(
                                "error",
                                f"API returned HTTP {response.status_code}"
                            )
                        )
                    else:
                        st.session_state["migration_result"] = data

                except (requests.RequestException, ValueError) as error:
                    st.error(f"Backend connection failed: {error}")

    if "migration_result" in st.session_state:
        result = st.session_state["migration_result"]

        st.subheader("Migration Guidance")
        st.markdown(str(result.get("answer", "")))

        st.subheader("Retrieved Documentation Sources")

        sources = result.get("sources", [])

        if sources:
            for source in sources:
                if (
                    isinstance(source, str)
                    and source.startswith("https://")
                ):
                    st.markdown(f"- [{source}]({source})")
        else:
            st.info("No sources returned.")

    st.caption(
        "Experimental system. Generated code has not "
        "been executed or verified."
    )

with results_tab:
    st.subheader("Saved 30-Question Benchmark")

    file_path = (
        Path(__file__).resolve().parent
        / "data"
        / "benchmark_outputs.csv"
    )

    if not file_path.exists():
        st.info(
            "Copy benchmark_outputs.csv into your local "
            "data/ folder to view saved answers."
        )

    else:
        results = pd.read_csv(file_path)

        case_ids = sorted(
            results["case_id"]
            .dropna()
            .astype(int)
            .unique()
        )

        case_id = st.selectbox(
            "Benchmark case",
            case_ids,
            format_func=lambda x: f"Case {x + 1}"
        )

        selected = results[
            results["case_id"] == case_id
        ]

        if not selected.empty:
            st.write(
                "**Question:**",
                selected.iloc[0]["question"]
            )

            st.write(
                "**Proposed expected migration:**",
                selected.iloc[0]["expected_migration"]
            )

            for name in [
                "LLM-only",
                "General RAG",
                "Version-aware RAG"
            ]:
                answer_rows = selected[
                    selected["configuration"] == name
                ]

                if not answer_rows.empty:
                    with st.expander(
                        name,
                        expanded=(name == "Version-aware RAG")
                    ):
                        st.markdown(
                            str(answer_rows.iloc[0]["answer"])
                        )

        st.caption(
            "Saved model outputs, not live predictions "
            "or verified accuracy scores."
        )
