import streamlit as st
import requests
import time

# ============ CONFIG ============
API_URL = "http://localhost:8000"

# ============ PAGE CONFIG ============
st.set_page_config(
    page_title="Medical RAG Chatbot",
    page_icon="🏥",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============ STYLING ============
st.markdown("""
    <style>
    .main {
        max-width: 800px;
        margin: 0 auto;
    }
    .stTextInput > div > div > input {
        font-size: 16px;
    }
    .answer-box {
        background-color: #f0f8ff;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #0078d4;
        margin-top: 20px;
    }
    .source-box {
        background-color: #e8f5e9;
        padding: 12px;
        border-radius: 8px;
        margin-top: 10px;
        font-size: 14px;
    }
    .metrics-box {
        background-color: #fff3e0;
        padding: 10px;
        border-radius: 8px;
        margin-top: 10px;
        font-size: 13px;
    }
    </style>
""", unsafe_allow_html=True)

# ============ HEADER ============
st.title("🏥 Medical RAG Chatbot")
st.markdown("*Ask medical questions based on trusted documents*")
st.divider()

# ============ QUERY INPUT ============
query = st.text_input(
    "Enter your medical question:",
    placeholder="e.g., What are the symptoms of diabetes?",
    label_visibility="collapsed"
)

# ============ SUBMIT BUTTON ============
if st.button("🔍 Search", use_container_width=True, type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching medical database..."):
            try:
                # Call FastAPI endpoint
                response = requests.post(
                    f"{API_URL}/chat",
                    json={"query": query},
                    timeout=30
                )

                if response.status_code == 200:
                    data = response.json()

                    # Handle error responses
                    if "error" in data:
                        st.error(f"Error: {data['error']}")
                    else:
                        # Display Answer
                        st.markdown("### 📋 Answer")
                        st.markdown(
                            f'<div class="answer-box">{data.get("answer", "No answer available")}</div>',
                            unsafe_allow_html=True
                        )

                        # Display Source
                        st.markdown("### 📚 Source")
                        sources = data.get("sources", "No source available")
                        st.markdown(
                            f'<div class="source-box"><strong>📄</strong> {sources}</div>',
                            unsafe_allow_html=True
                        )

                        # Display Metrics
                        latency = data.get("latency", 0)
                        relevance = data.get("relevance_score", 0)

                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("⚡ Latency", f"{latency:.3f}s")
                        with col2:
                            st.metric("🎯 Relevance Score", f"{relevance:.3f}")
                else:
                    st.error(f"API Error: {response.status_code}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "❌ Cannot connect to API. Make sure FastAPI is running:\n\n"
                    "`uvicorn app.main:app --reload`"
                )
            except requests.exceptions.Timeout:
                st.error("⏱️ Request timeout. The server took too long to respond.")
            except Exception as e:
                st.error(f"Error: {str(e)}")

# ============ INFO SECTION ============
st.divider()
with st.expander("ℹ️ How to use"):
    st.markdown("""
    1. **Enter your question** in the search box above
    2. **Click "Search"** to query the medical database
    3. **View the answer** extracted from trusted medical documents
    4. **Check the source** to see where the answer came from
    5. **Review metrics** to understand response quality

    **Note:** This chatbot answers ONLY from retrieved medical documents. 
    If information is not found, it will say "I don't know".
    """)

with st.expander("🚀 Setup Instructions"):
    st.markdown("""
    **Terminal 1 - Start the FastAPI backend:**
    ```bash
    uvicorn app.main:app --reload
    ```

    **Terminal 2 - Start the Streamlit UI:**
    ```bash
    streamlit run ui.py
    ```

    The API will run on `http://localhost:8000`
    The UI will run on `http://localhost:8501`
    """)
