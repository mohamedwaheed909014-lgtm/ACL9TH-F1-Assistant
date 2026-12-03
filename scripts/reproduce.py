"""Offline reproduction of the *selected* notebook model. Never imported by the app."""
import json
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
import tensorflow as tf
from f1.features import FEATURES, feature_table


def main():
    table = feature_table()
    train = table[table.year.between(1980, 2019)]
    val = table[table.year.between(2020, 2021)]
    test = table[table.year >= 2022]
    assert [len(train), len(val), len(test)] == [16693, 780, 1359]
    cols = list(FEATURES)
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    x = prep.fit_transform(train[cols])
    xv = prep.transform(val[cols])
    tf.keras.utils.set_random_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(10,)), tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(.2), tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001), loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    record = model.fit(x, train.podium, validation_data=(xv, val.podium), epochs=100,
                       batch_size=64, callbacks=[stop], verbose=0)
    med = prep[0].statistics_
    weights = model.get_weights()
    bundle = {"features": cols, "threshold": .37, "median": med.tolist(),
              "mean": prep[1].mean_.tolist(), "scale": prep[1].scale_.tolist(),
              "weights": [v.tolist() for v in weights],
              "background": train[cols].sample(100, random_state=42).astype(object)
                           .where(lambda df: df.notna(), None).values.tolist(),
              "limits": {c: [float(table[c].min()), float(table[c].max())] for c in cols}}
    bundle["limits"]["grid"][0] = 0
    target = Path("artifacts")
    target.mkdir(exist_ok=True)
    (target/"podium.json").write_text(json.dumps(bundle, allow_nan=False))
    row = test[(test.year == 2022) & (test.name == "Bahrain Grand Prix") & (test.driverId == 844)][cols].copy()
    def probability(frame):
        return model(prep.transform(frame), training=False).numpy().ravel()
    complete = float(probability(row)[0])
    row[["qualifying_position","q1_gap_percentage"]] = np.nan
    metrics = {"provenance": "Offline reproduction from the selected MS1 architecture, split and seed",
               "epochs": len(record.history["loss"]), "tensorflow_version": tf.__version__,
               "threshold_from_notebook": .37,
               "notebook": {"validation_ap": .756, "test_ap": .698, "leclerc_complete": .715, "leclerc_partial": .430},
               "reproduced": {"validation_ap": float(average_precision_score(val.podium, probability(val[cols]))),
                              "test_ap": float(average_precision_score(test.podium, probability(test[cols]))),
                              "leclerc_complete": complete, "leclerc_partial": float(probability(row)[0])}}
    from f1.podium import Podium
    loaded = Podium(target/"podium.json")
    np.testing.assert_allclose(loaded.probabilities(test[cols].to_numpy()), probability(test[cols]), atol=2e-6)
    (target/"reproduction.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
