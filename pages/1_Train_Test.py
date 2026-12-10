                        ])

                        preprocessor = ColumnTransformer(
                            transformers=[
                                ("num", numeric_transformer, num_cols),
                                ("cat", categorical_transformer, cat_cols),
                            ]
                        )

                        target_encoder = None
                        if task_type == "Classification":
                            target_encoder = LabelEncoder()
                            y = target_encoder.fit_transform(y_raw.astype(str))
                            model = RandomForestClassifier(n_estimators=100, random_state=42)
                        else:
                            y = pd.to_numeric(y_raw, errors="coerce")
                            model = RandomForestRegressor(n_estimators=100, random_state=42)

                        full_pipeline = Pipeline(steps=[
                            ("preprocessor", preprocessor),
                            ("model", model),
                        ])

                        full_pipeline.fit(X, y)
                        y_pred = full_pipeline.predict(X)

                        # Keep model in session and download buffer
                        model_bundle = {
                            "pipeline": full_pipeline,
                            "target_encoder": target_encoder,
                            "feature_columns": feature_cols,
                            "cat_columns": cat_cols,
                            "task_type": task_type,
                        }

                        buffer = io.BytesIO()
                        joblib.dump(model_bundle, buffer)
                        buffer.seek(0)

                        st.session_state["trained_bundle"] = model_bundle
                        st.session_state["trained_y"] = y
                        st.session_state["trained_y_pred"] = y_pred
                        st.session_state["trained_task"] = task_type
                        st.session_state["model_bytes"] = buffer.getvalue()

                if "trained_bundle" in st.session_state:
                    y = st.session_state["trained_y"]
                    y_pred = st.session_state["trained_y_pred"]
                    saved_task = st.session_state["trained_task"]

                    if saved_task == "Classification":
                        score = accuracy_score(y, y_pred)
                        st.success(f"✅ Training Complete! Accuracy: **{score * 100:.2f}%**")
                    else:
                        score = r2_score(y, y_pred)
                        st.success(f"✅ Training Complete! R² Score: **{score:.4f}**")

                    st.info("💾 Model ready in your session. Open Predict using the sidebar.")
                    st.download_button(
                        label="⬇️ Download trained_model.pkl",
                        data=st.session_state["model_bytes"],
                        file_name="trained_model.pkl",
                        mime="application/octet-stream",
                        use_container_width=True
                    )

    # Step 4: Predicted vs Actual Chart (Shown after training)
    if "trained_bundle" in st.session_state:
        st.write("")
        with st.container(border=True):
            st.markdown("#### 📈 Predicted vs Actual Comparison")
            y = st.session_state["trained_y"]
            y_pred = st.session_state["trained_y_pred"]
            saved_task = st.session_state["trained_task"]

            fig2, ax2 = plt.subplots(figsize=(8, 3.2))
            fig2.patch.set_facecolor("#FFFFFF")
            ax2.set_facecolor("#F8FAFC")
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.grid(axis="y", linestyle="--", alpha=0.4)

            if saved_task == "Classification":
                comp_df = pd.DataFrame({
                    "Actual": pd.Series(y).value_counts(),
                    "Predicted": pd.Series(y_pred).value_counts(),
                }).fillna(0)
                comp_df.plot(kind="bar", ax=ax2, color=["#2563EB", "#F59E0B"], width=0.55)
                ax2.set_title("Distribution of Actual vs Predicted Classes", fontsize=11, fontweight="bold")
                ax2.set_xlabel("Class Index")
                ax2.set_ylabel("Count")
                plt.xticks(rotation=0)
            else:
                ax2.scatter(y, y_pred, alpha=0.7, color="#2563EB", edgecolors="white", s=50)
                ax2.plot([y.min(), y.max()], [y.min(), y.max()], color="#EF4444", linestyle="--", lw=2, label="Ideal Fit")
                ax2.set_title("Actual vs Predicted Values", fontsize=11, fontweight="bold")
                ax2.set_xlabel("Actual Values")
                ax2.set_ylabel("Predicted Values")
                ax2.legend()
            plt.tight_layout()
            st.pyplot(fig2)
