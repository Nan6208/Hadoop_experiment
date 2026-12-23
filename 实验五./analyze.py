import json
import os
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator


BASE = Path(__file__).resolve().parent
OUT = BASE / "output"
PROCESSED = BASE / "processed"
MODELS = BASE / "models"

for directory in [OUT, PROCESSED, MODELS]:
    directory.mkdir(parents=True, exist_ok=True)

DATA_DIR = os.environ.get(
    "MOVIE_DATA_DIR",
    (BASE / "data" / "ml-latest-small").as_uri()
).rstrip("/")

spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("MovieAnalysisAndALS")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.sql.warehouse.dir", (BASE / "warehouse").as_uri())
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")


def save_csv(name, dataframe):
    # 这里只收集汇总结果，不收集完整评分数据进行分析。
    rows = [row.asDict() for row in dataframe.collect()]
    pd.DataFrame(rows, columns=dataframe.columns).to_csv(
        OUT / name, index=False, encoding="utf-8"
    )


def make_als(params):
    return ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=params["rank"],
        regParam=params["regParam"],
        maxIter=8,
        seed=42,
        implicitPrefs=False,
        coldStartStrategy="drop",
        numUserBlocks=2,
        numItemBlocks=2
    )


print("1. Reading data:", DATA_DIR, flush=True)

movies_raw = (
    spark.read
    .option("header", True)
    .option("escape", '"')
    .schema("movieId INT, title STRING, genres STRING")
    .csv(DATA_DIR + "/movies.csv")
)

ratings_raw = (
    spark.read
    .option("header", True)
    .option("escape", '"')
    .schema(
        "userId INT, movieId INT, rating FLOAT, timestamp LONG"
    )
    .csv(DATA_DIR + "/ratings.csv")
)

raw_count = ratings_raw.count()

print("2. Cleaning data", flush=True)

movies = (
    movies_raw
    .dropna(subset=["movieId", "title", "genres"])
    .filter(F.col("movieId") > 0)
    .dropDuplicates(["movieId"])
    .cache()
)

ratings = (
    ratings_raw
    .dropna(subset=["userId", "movieId", "rating", "timestamp"])
    .filter(
        (F.col("userId") > 0)
        & (F.col("movieId") > 0)
        & (F.col("rating") >= 0.5)
        & (F.col("rating") <= 5.0)
        & (F.col("timestamp") > 0)
    )
    .join(movies.select("movieId"), "movieId", "inner")
    .dropDuplicates(["userId", "movieId"])
    .repartition(4)
    .cache()
)

rating_count = ratings.count()
if rating_count == 0:
    raise RuntimeError("No valid ratings after cleaning.")

user_count = ratings.select("userId").distinct().count()
movie_count = movies.count()
rated_movie_count = ratings.select("movieId").distinct().count()
average_rating = float(ratings.agg(F.avg("rating")).first()[0])

ratings.write.mode("overwrite").parquet(
    (PROCESSED / "ratings").as_uri()
)
movies.write.mode("overwrite").parquet(
    (PROCESSED / "movies").as_uri()
)

print("3. Computing statistics", flush=True)

rating_dist = (
    ratings.groupBy("rating")
    .agg(F.count("*").alias("rating_count"))
    .orderBy("rating")
)
save_csv("rating_dist.csv", rating_dist)

genre_stats = (
    movies
    .select(F.explode(F.split("genres", r"\|")).alias("genre"))
    .groupBy("genre")
    .agg(F.count("*").alias("movie_count"))
    .orderBy(F.desc("movie_count"))
)
save_csv("genre_stats.csv", genre_stats)

yearly = (
    ratings
    .withColumn("year", F.year(F.from_unixtime("timestamp")))
    .groupBy("year")
    .agg(F.count("*").alias("rating_count"))
    .orderBy("year")
)
save_csv("yearly.csv", yearly)

movie_stats = (
    ratings.groupBy("movieId")
    .agg(
        F.count("*").alias("rating_count"),
        F.avg("rating").alias("avg_rating")
    )
    .join(movies, "movieId", "inner")
    .orderBy(F.desc("rating_count"))
)
save_csv("movie_stats.csv", movie_stats)

users = (
    ratings.groupBy("userId")
    .agg(F.count("*").alias("rating_count"))
    .orderBy("userId")
)
save_csv("users.csv", users)

print("4. Splitting train / validation / test", flush=True)

train, valid, test = ratings.randomSplit(
    [0.70, 0.15, 0.15], seed=42
)
train = train.cache()
valid = valid.cache()
test = test.cache()

train_count = train.count()
valid_count = valid.count()
test_count = test.count()

if min(train_count, valid_count, test_count) == 0:
    raise RuntimeError("A data split is empty.")

evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)

configs = [
    {"rank": 10, "regParam": 0.1},
    {"rank": 20, "regParam": 0.1}
]
trials = []

print("5. Comparing ALS parameters on validation set", flush=True)

for params in configs:
    print("Training:", params, flush=True)
    model = make_als(params).fit(train)
    predictions = model.transform(valid).cache()
    used = predictions.count()

    if used == 0:
        raise RuntimeError("No evaluable validation predictions.")

    rmse = evaluator.evaluate(predictions)
    trials.append({
        **params,
        "validation_rmse": float(rmse),
        "validation_coverage": used / valid_count
    })

    print("Validation RMSE:", rmse, flush=True)
    predictions.unpersist()

pd.DataFrame(trials).to_csv(
    OUT / "validation.csv", index=False
)

winner = min(trials, key=lambda row: row["validation_rmse"])
best_params = {
    "rank": winner["rank"],
    "regParam": winner["regParam"]
}

print("6. Evaluating selected parameters on test set", flush=True)

train_valid = train.unionByName(valid).cache()
evaluation_model = make_als(best_params).fit(train_valid)
test_predictions = evaluation_model.transform(test).cache()

test_used = test_predictions.count()
if test_used == 0:
    raise RuntimeError("No evaluable test predictions.")

als_rmse = float(evaluator.evaluate(test_predictions))

# 基线只使用训练集+验证集的平均分，并在相同测试记录上评估。
training_mean = float(
    train_valid.agg(F.avg("rating")).first()[0]
)
baseline_predictions = test_predictions.withColumn(
    "prediction", F.lit(training_mean)
)
baseline_rmse = float(evaluator.evaluate(baseline_predictions))

metrics = {
    "spark_version": spark.version,
    "raw_ratings": raw_count,
    "clean_ratings": rating_count,
    "removed_ratings": raw_count - rating_count,
    "users": user_count,
    "movies": movie_count,
    "rated_movies": rated_movie_count,
    "average_rating": average_rating,
    "train_rows": train_count,
    "validation_rows": valid_count,
    "test_rows": test_count,
    "test_evaluated_rows": test_used,
    "test_coverage": test_used / test_count,
    "best_params": best_params,
    "als_test_rmse": als_rmse,
    "baseline_test_rmse": baseline_rmse
}

print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)

test_predictions.unpersist()

print("7. Training serving model on all clean ratings", flush=True)

serving_model = make_als(best_params).fit(ratings)
serving_model.write().overwrite().save(
    (MODELS / "als").as_uri()
)

with open(OUT / "metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, ensure_ascii=False, indent=2)

print("ALL DONE: statistics, evaluation and model saved.", flush=True)

spark.stop()
