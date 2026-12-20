# ============================================================================
# Model export for the demo application.
# Run inside notebooks/supplementary/initial_experiment.ipynb, where the
# following objects already exist:
#   - Xdf, y                             (section 5: feature matrix)
#   - build_preprocessor(svd_k, pca_k)   (section 5: pipeline definition)
#   - make_models()                      (section 7: classifiers)
#
# Produces model_detektor_catboost_469.joblib; copy it to
# apps/detektor-ai-teks/backend/artifacts/.
# ============================================================================
import joblib
import sklearn
import catboost
from sklearn.pipeline import Pipeline

BEST_SVD, BEST_PCA = 300, 150   # 300 + 150 + 18 + 1 = 469 dimensions

final_pipe = Pipeline([
    ("pre", build_preprocessor(BEST_SVD, BEST_PCA)),
    ("clf", make_models()["CatBoost"]),
])

# train on all internal data
final_pipe.fit(Xdf, y)

joblib.dump(final_pipe, "model_detektor_catboost_469.joblib")
print("Saved model_detektor_catboost_469.joblib")
print("Record these versions and pin them in backend/requirements.txt:")
print("   scikit-learn =", sklearn.__version__)
print("   catboost     =", catboost.__version__)
