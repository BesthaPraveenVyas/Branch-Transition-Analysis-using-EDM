import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import math
import base64

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(page_title="Prana Data Analysis", layout="wide")

# ---------------------------
# Session state
# ---------------------------
if "df" not in st.session_state:
    st.session_state.df = None
if "analysis_started" not in st.session_state:
    st.session_state.analysis_started = False
if "student_column" not in st.session_state:
    st.session_state.student_column = None

# ---------------------------
# Home page
# ---------------------------
logo_path = r"C:/Users/praveen_vyas/OneDrive/Desktop/Reseach Work/GUI/Logo.jpg"

def set_background(img_path, opacity=0.2):
    with open(img_path, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    css = f"""
    <style>
    body {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
        background-position: center;
    }}
    .stApp {{
        background: none;
    }}
    /* Overlay for opacity effect */
    .stApp::after {{
        content:"";
        position:fixed;
        top:0;
        left:0;
        width:100%;
        height:100%;
        background-color:white;
        opacity:{1-opacity};
        z-index:-1;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

set_background(logo_path, opacity=0.2)

st.markdown(
    """
    <div style="text-align: center; color: black;">
        <h1>Students Branch Preference Analysis</h1>
        <p>Upload the Excel sheet to begin analyzing community data</p>
    </div>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader("Upload your Excel file", type=["xlsx"])
if uploaded_file:
    df = pd.read_excel(uploaded_file)
    df.columns = df.columns.str.strip()
    df.rename(columns={'Current Branch':'Current', 'Williness':'Willing', 'Reason Column':'Reason'}, inplace=True)
    st.session_state.df = df

    # Automatically take the first column as student column
    student_col = df.columns[0]
    st.session_state.student_column = student_col

    st.success(f"File uploaded successfully")
    if st.button("Analyse Data"):
        st.session_state.analysis_started = True

# ---------------------------
# Analysis section
# ---------------------------
if st.session_state.analysis_started:
    df = st.session_state.df
    student_col = st.session_state.student_column
    total_students = len(df)
    st.title("Step-by-Step Data Analysis")

    step = st.slider("Step through analysis", 1, 8, 1)  # Slider goes to Step 8

    # ---------------------------
    # Step 1: Support & Confidence
    # ---------------------------
    if step >= 1:
        st.subheader("Support & Confidence (Current → Willing)")
        pair_count = df.groupby(["Current","Willing"]).size().reset_index(name="Count")
        pair_count["Support"] = pair_count["Count"] / total_students
        current_totals = df["Current"].value_counts()
        pair_count["Confidence"] = pair_count["Count"] / pair_count["Current"].map(current_totals)
        support_matrix = pair_count.pivot(index="Current", columns="Willing", values="Support").fillna(0.0)
        confidence_matrix = pair_count.pivot(index="Current", columns="Willing", values="Confidence").fillna(0.0)
        col1, col2 = st.columns(2)
        with col1:
            st.write("Support Table")
            st.dataframe(support_matrix)
        with col2:
            st.write("Confidence Table")
            st.dataframe(confidence_matrix)

    # ---------------------------
    # Step 2: Heatmaps
    # ---------------------------
    if step >= 2:
        st.subheader("Heatmaps")
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(8,5))
            sns.heatmap(support_matrix, annot=True, cmap="Blues", fmt=".2f", ax=ax)
            ax.set_title("Support Heatmap")
            st.pyplot(fig)
        with col2:
            fig2, ax2 = plt.subplots(figsize=(8,5))
            sns.heatmap(confidence_matrix, annot=True, cmap="Purples", fmt=".2f", ax=ax2)
            ax2.set_title("Confidence Heatmap")
            st.pyplot(fig2)

    # ---------------------------
    # Step 3: Bar chart & Network Graph
    # ---------------------------
    if step >= 3:
        st.subheader("Bar Chart & Network Graph")
        col1, col2 = st.columns(2)
        with col1:
            fig3, ax3 = plt.subplots(figsize=(8,5))
            sns.barplot(data=pair_count, x="Current", y="Support", hue="Willing", ax=ax3)
            ax3.set_ylabel("Support")
            ax3.set_xlabel("Current Branch")
            ax3.legend(title="Willing Branch")
            st.pyplot(fig3)
        with col2:
            edges = pair_count[["Current","Willing","Support"]]
            graph = nx.DiGraph()
            for idx, row in edges.iterrows():
                graph.add_edge(row["Current"], row["Willing"], weight=row["Support"])
            fig4, ax4 = plt.subplots(figsize=(8,5))
            pos = nx.spring_layout(graph)
            nx.draw_networkx_nodes(graph, pos, node_size=1500, node_color="lightgreen", ax=ax4)
            weights = [graph[u][v]['weight']*10 for u,v in graph.edges()]
            nx.draw_networkx_edges(graph, pos, width=weights, arrowstyle='-|>', arrowsize=20, ax=ax4)
            nx.draw_networkx_labels(graph, pos, font_size=10, font_weight='bold', ax=ax4)
            ax4.set_title("Branch Preference Network")
            ax4.axis('off')
            st.pyplot(fig4)

    # ---------------------------
    # Step 4: Reason Support & Confidence
    # ---------------------------
    if step >= 4:
        st.subheader("Reason Support & Confidence")
        triplet_count = df.groupby(["Current","Willing","Reason"]).size().reset_index(name="Reason Count")
        triplet_count["Support"] = triplet_count["Reason Count"] / total_students
        pair_count2 = df.groupby(["Current","Willing"]).size().reset_index(name="Pair Count")
        triplet_count = triplet_count.merge(pair_count2, on=["Current","Willing"], how="left")
        triplet_count["Confidence"] = triplet_count["Reason Count"] / triplet_count["Pair Count"]

        reasons = triplet_count["Reason"].unique()
        reason_mapping = {r: f"R{i+1}" for i,r in enumerate(reasons)}
        triplet_count["Reason_ID"] = triplet_count["Reason"].map(reason_mapping)

        st.markdown("**Reason Mapping:**")
        for r, rid in reason_mapping.items():
            st.write(f"{rid} → {r}")

        st.write("Reason counts per Current→Willing:")
        st.dataframe(triplet_count[["Current","Willing","Reason","Reason Count"]])

        support_triplet_matrix = triplet_count.pivot(index=["Current","Willing"], columns="Reason_ID", values="Support").fillna(0.0)
        confidence_triplet_matrix = triplet_count.pivot(index=["Current","Willing"], columns="Reason_ID", values="Confidence").fillna(0.0)

        col1, col2 = st.columns(2)
        with col1:
            st.write("Reason Support Matrix")
            st.dataframe(support_triplet_matrix)
        with col2:
            st.write("Reason Confidence Matrix")
            st.dataframe(confidence_triplet_matrix)

        col3, col4 = st.columns(2)
        with col3:
            fig_sup, ax_sup = plt.subplots(figsize=(12,6))
            sns.heatmap(support_triplet_matrix, annot=True, cmap="Blues", fmt=".2f", ax=ax_sup)
            ax_sup.set_title("Reason Support Heatmap")
            st.pyplot(fig_sup)
        with col4:
            fig_conf, ax_conf = plt.subplots(figsize=(12,6))
            sns.heatmap(confidence_triplet_matrix, annot=True, cmap="Purples", fmt=".2f", ax=ax_conf)
            ax_conf.set_title("Reason Confidence Heatmap")
            st.pyplot(fig_conf)

    # ---------------------------
    # Step 5: Reason Probability & Entropy
    # ---------------------------
    if step >= 5:
        st.subheader("Reason Probability & Entropy")
        reason_count = df.groupby("Reason").size().reset_index(name="Count")
        reason_count["Probability"] = reason_count["Count"] / reason_count["Count"].sum()
        reason_count["Entropy"] = reason_count["Probability"].apply(lambda p: -p*math.log2(p) if p>0 else 0)

        col1, col2 = st.columns(2)
        with col1:
            st.write("Probability per Reason")
            st.dataframe(reason_count[["Reason","Probability"]])
        with col2:
            st.write("Entropy per Reason")
            st.dataframe(reason_count[["Reason","Entropy"]])

        col3, col4 = st.columns(2)
        with col3:
            fig_prob, ax_prob = plt.subplots(figsize=(12,6))
            sns.heatmap(reason_count.set_index("Reason")[["Probability"]], annot=True, cmap="Greens", fmt=".6f", ax=ax_prob)
            ax_prob.set_title("Probability Heatmap")
            st.pyplot(fig_prob)
        with col4:
            fig_ent, ax_ent = plt.subplots(figsize=(12,6))
            sns.heatmap(reason_count.set_index("Reason")[["Entropy"]], annot=True, cmap="Reds", fmt=".6f", ax=ax_ent)
            ax_ent.set_title("Entropy Heatmap")
            st.pyplot(fig_ent)

    # ---------------------------
    # Step 6: Decision Table with Dynamic Buffer
    # ---------------------------
    if step >= 6:
        st.subheader("Decision Table for Management with Dynamic Buffer Logic")
        decision_df = triplet_count.groupby(["Current","Willing","Reason","Reason_ID"]).agg(
            Support=('Support','first'), Confidence=('Confidence','first')
        ).reset_index()
        decision_df = decision_df.merge(reason_count[["Reason","Probability","Entropy"]], on="Reason", how="left")

        prob_max = reason_count["Probability"].max()
        prob_min = reason_count["Probability"].min()
        ent_max = reason_count["Entropy"].max()
        ent_min = reason_count["Entropy"].min()
        ent_mid = (ent_max + ent_min)/2

        def dynamic_buffer_decision(row):
            if row["Entropy"] >= ent_mid: return "High entropy — do NOT implement"
            elif row["Probability"] >= prob_max * 0.8 and row["Entropy"] <= ent_min * 1.2: return "Highly Recommended"
            elif row["Probability"] <= prob_min * 1.2 and row["Entropy"] <= ent_min * 1.2: return "Consider cautiously"
            elif prob_min * 1.2 < row["Probability"] < prob_max * 0.8 and row["Entropy"] <= ent_min * 1.2: return "Scatter decision — analyze further"
            else: return "Low recommendation"

        decision_df["Decision"] = decision_df.apply(dynamic_buffer_decision, axis=1)
        st.write("Decision Table based on Dynamic Buffers:")
        st.dataframe(decision_df[["Current","Willing","Reason","Reason_ID","Support","Confidence","Probability","Entropy","Decision"]])

        # Student-level Decision Table
        student_decision_df = df.merge(decision_df[["Current","Willing","Reason","Decision"]],
                                       on=["Current","Willing","Reason"], how="left")
        decision_counts = student_decision_df.groupby(["Decision","Current","Willing"]).size().reset_index(name="Student Count")
        st.write("Student-Level Decisions with Counts:")
        st.dataframe(decision_counts)
        st.write("All students with their corresponding decision:")
        st.dataframe(student_decision_df[["Current","Willing","Reason","Decision"]])

    # ---------------------------
    # Step 7: Qualities Table with Student Lists
    # ---------------------------
    if step >= 7:
        st.subheader("Step 7: Branch Qualities with Student Lists")

        # Prepare data: group by Current, Willing, Reason and collect students
        step7_df = student_decision_df.groupby(
            ["Current", "Willing", "Reason"]
        ).agg(
            Count=("Decision", "size"),
            Students=(student_col, lambda x: list(x))
        ).reset_index()

        # Optionally filter by Current branch
        current_options = step7_df["Current"].unique()
        selected_current = st.selectbox("Filter by Current Branch", ["All"] + list(current_options))

        display_df = step7_df.copy()
        if selected_current != "All":
            display_df = display_df[display_df["Current"] == selected_current]

        # Function to display student list in popup
        def show_students(students_list):
            students_str = "\n".join(students_list)
            st.toast(f"Students:\n{students_str}", icon="📋")

        # Display table with button for student list
        for idx, row in display_df.iterrows():
            col1, col2, col3, col4, col5 = st.columns([2,2,2,1,2])
            col1.write(row["Current"])
            col2.write(row["Willing"])
            col3.write(row["Reason"])
            col4.write(row["Count"])
            if col5.button("Show Students", key=f"students_{idx}"):
                show_students(row["Students"])

    # ---------------------------
    # Step 8: Total Entropy Display
    # ---------------------------
    if step >= 8:
        st.subheader("Step 8: Total Entropy of Reasons")

        # Calculate total entropy (sum of individual reason entropies)
        total_entropy = reason_count["Entropy"].sum()

        # Display with custom style
        st.markdown(
            f"""
            <div style="
                background-color: #1E90FF;
                color: white;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                font-size: 24px;
                font-weight: bold;
            ">
                The Total Calculated Entropy of Reasons is: {total_entropy:.6f}
            </div>
            """,
            unsafe_allow_html=True
        )
