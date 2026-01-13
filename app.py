"""
app.py - Streamlit demo
Usage:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Immunology Risk Demo", layout="wide")
st.title("Immunology risk demo — predict autoimmune-positive")

@st.cache_resource
def load_model():
    # Compatibility shim: some scikit-learn versions store private
    # helper classes (like `_RemainderColsList`) that may not exist in
    # the running sklearn version. When unpickling a pipeline saved with
    # a different sklearn release, pickle may fail with:
    #   AttributeError: Can't get attribute '_RemainderColsList' on module
    # To work around this, ensure a minimal placeholder class exists
    """
    app.py - Streamlit demo
    Usage:
        streamlit run app.py
    """

    import streamlit as st
    import pandas as pd
    import joblib
    import numpy as np
    import matplotlib.pyplot as plt

    st.set_page_config(page_title="Immunology Risk Demo", layout="wide")
    st.title("Immunology risk demo — predict autoimmune-positive")

    @st.cache_resource
    def load_model():
        # Compatibility shim: some scikit-learn versions store private
        # helper classes (like `_RemainderColsList`) that may not exist in
        # the running sklearn version. When unpickling a pipeline saved with
        # a different sklearn release, pickle may fail with:
        #   AttributeError: Can't get attribute '_RemainderColsList' on module
        # To work around this, ensure a minimal placeholder class exists
        # on the expected module before loading.
        try:
            import importlib

            mod = importlib.import_module("sklearn.compose._column_transformer")
            if not hasattr(mod, "_RemainderColsList"):
                class _RemainderColsList(list):
                    """Compatibility placeholder for older pickled ColumnTransformer."""

                setattr(mod, "_RemainderColsList", _RemainderColsList)
        except Exception:
            # If anything goes wrong while preparing the shim, continue and
            # let joblib.load raise the original error so the user can see it.
            pass

        try:
            return joblib.load("model.joblib")
        except Exception as e:
            # Surface a helpful message in Streamlit and re-raise so the
            # runtime shows the original traceback for debugging.
            st.error(
                "Failed to load model.joblib. This can happen when the model was "
                "saved with a different scikit-learn version. Error: " + str(e)
            )
            raise


    clf = load_model()
    st.sidebar.write("Model loaded.")

    uploaded = st.file_uploader("Upload CSV with same schema (Patient_ID optional)", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV to predict. Or use the sample button.")
        if st.button("Use sample rows (first 5 from data.csv)"):
            try:
                df_sample = pd.read_csv("data.csv").head(5)
                st.write(df_sample)
                uploaded = "used_sample"
                data_df = df_sample
            except Exception as e:
                st.error("Could not load local data.csv sample: " + str(e))
                uploaded = None
    else:
        data_df = pd.read_csv(uploaded)

    if uploaded:
        st.subheader("Preview uploaded data")
        st.dataframe(data_df.head())

        # Prepare features (drop Patient_ID if present)
        data_in = data_df.drop(columns=["Patient_ID"], errors="ignore")

        # predict
        preds = clf.predict(data_in)
        probs = clf.predict_proba(data_in) if hasattr(clf, "predict_proba") else None

        data_df["prediction"] = preds
        if probs is not None:
            # for binary case, probability of class 1
            if probs.shape[1] == 2:
                data_df["prob_pos"] = probs[:, 1]
            else:
                # multiclass: highest probability
                data_df["prob_max"] = probs.max(axis=1)

        st.subheader("Predictions")
        st.write(data_df[["prediction"] + (["prob_pos"] if "prob_pos" in data_df.columns else [])].head())

        # SHAP explainability (try/except because shap can be heavy)
        if st.button("Explain first sample (SHAP)"):
            try:
                import shap

                # preprocessed input for first sample
                # Need to access pipeline internals
                preproc = clf.named_steps["preproc"]
                model = clf.named_steps["clf"]
                # transform single sample
                Xs = preproc.transform(data_in)
                # feature names
                num_feats = (
                    preproc.transformers_[0][2]
                    if preproc.transformers_[0][0] == "num"
                    else []
                )
                bin_feats = (
                    preproc.transformers_[1][2]
                    if preproc.transformers_[1][0] == "bin"
                    else []
                )
                cat_feats = (
                    preproc.transformers_[2][2]
                    if preproc.transformers_[2][0] == "cat"
                    else []
                )
                # get onehot names if any
                cat_names = []
                try:
                    ohe = preproc.named_transformers_["cat"].named_steps["onehot"]
                    cat_names = list(ohe.get_feature_names_out(cat_feats))
                except Exception:
                    cat_names = []
                feature_names = list(num_feats) + list(bin_feats) + list(cat_names)

                explainer = shap.TreeExplainer(model)
                # compute shap values for first sample only (faster)
                shap_vals = explainer.shap_values(Xs[:1])
                # For binary classification shap_values is list-like; handle both
                st.write("Displaying SHAP plot (may take a second)...")
                if isinstance(shap_vals, list):
                    # binary -> shap_vals[1] or multiclass -> list
                    arr = shap_vals[1] if len(shap_vals) == 2 else shap_vals[0]
                else:
                    arr = shap_vals

                # Prefer new API: shap.plots.force(base_value, shap_values, ...)
                base = explainer.expected_value
                if isinstance(base, (list, tuple)):
                    base_val = base[1] if len(base) == 2 else base[0]
                else:
                    base_val = base

                plotted = False
                try:
                    # Try the newer plotting API first
                    shap.plots.force(
                        base_val, arr[0], feature_names=feature_names, matplotlib=True
                    )
                    plt.tight_layout()
                    st.pyplot(bbox_inches="tight", dpi=150)
                    plotted = True
                except Exception:
                    # Fallback to the older force_plot signature
                    try:
                        shap.force_plot(
                            base_val,
                            arr[0],
                            feature_names=feature_names,
                            matplotlib=True,
                            show=False,
                        )
                        plt.tight_layout()
                        st.pyplot(bbox_inches="tight", dpi=150)
                        plotted = True
                    except Exception as e_inner:
                        # Re-raise outer exception to be caught below
                        raise e_inner

                if not plotted:
                    raise RuntimeError(
                        "Could not render SHAP force plot with available SHAP APIs"
                    )
            except Exception as e:
                st.error("SHAP explanation failed: " + str(e))
                st.info("Install shap and try again, or skip SHAP during the demo.")

        st.success("Done. Use the prediction table + SHAP to explain the model's outputs to judges.")