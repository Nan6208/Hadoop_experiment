import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.recommendation import ALSModel


BASE = Path(__file__).resolve().parent
OUT = BASE / "output"

st.set_page_config(
    page_title="Spark 电影分析与推荐",
    layout="wide"
)
st.title("基于 Spark 的电影数据分析与个性化推荐系统")

if (
    not (OUT / "metrics.json").exists()
    or not (BASE / "models" / "als").exists()
):
    st.warning("请先成功运行 analyze.py，完成统计和模型训练。")
    st.stop()

with open(OUT / "metrics.json", encoding="utf-8") as file:
    metrics = json.load(file)


def read_result(name):
    return pd.read_csv(OUT / name)


def to_pandas(dataframe):
    rows = [row.asDict() for row in dataframe.collect()]
    return pd.DataFrame(rows, columns=dataframe.columns)


@st.cache_resource
def get_backend():
    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("MovieRecommendationWeb")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.host", "127.0.0.1")
        .config(
            "spark.sql.warehouse.dir",
            (BASE / "warehouse").as_uri()
        )
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    ratings = spark.read.parquet(
        (BASE / "processed" / "ratings").as_uri()
    ).cache()
    movies = spark.read.parquet(
        (BASE / "processed" / "movies").as_uri()
    )
    model = ALSModel.load(
        (BASE / "models" / "als").as_uri()
    )
    return spark, ratings, movies, model


page = st.sidebar.radio(
    "功能",
    ["数据概览", "个性化推荐", "算法评估"]
)
st.sidebar.caption(
    f"Spark {metrics['spark_version']} · local[2]"
)

if page == "数据概览":
    cols = st.columns(4)
    cols[0].metric("用户数", f"{metrics['users']:,}")
    cols[1].metric("电影目录数量", f"{metrics['movies']:,}")
    cols[2].metric("有效评分数", f"{metrics['clean_ratings']:,}")
    cols[3].metric("平均评分", f"{metrics['average_rating']:.2f}")

    st.caption(
        f"原始评分 {metrics['raw_ratings']:,} 条；"
        f"清洗删除 {metrics['removed_ratings']:,} 条；"
        f"实际获得评分的电影 {metrics['rated_movies']:,} 部。"
    )

    left, right = st.columns(2)

    with left:
        st.subheader("评分分布")
        data = read_result("rating_dist.csv")
        st.plotly_chart(
            px.bar(data, x="rating", y="rating_count"),
            use_container_width=True
        )

    with right:
        st.subheader("电影类型分布")
        data = read_result("genre_stats.csv")
        st.plotly_chart(
            px.bar(data, x="genre", y="movie_count"),
            use_container_width=True
        )
        st.caption("一部电影可以属于多个类型，因此各类型数量之和可能超过电影总数。")

    st.subheader("各年份评分活动数量")
    data = read_result("yearly.csv")
    st.plotly_chart(
        px.line(data, x="year", y="rating_count", markers=True),
        use_container_width=True
    )
    st.caption("年份依据评分时间戳，按 UTC 转换。")

    movie_stats = read_result("movie_stats.csv")

    st.subheader("评分人数最多的 10 部电影")
    popular = movie_stats.nlargest(10, "rating_count")
    st.plotly_chart(
        px.bar(
            popular.sort_values("rating_count"),
            x="rating_count",
            y="title",
            orientation="h"
        ),
        use_container_width=True
    )

    st.subheader("电影查询与高分排行榜")
    keyword = st.text_input("输入电影名称关键词，可留空")
    minimum = st.slider("最低评分人数", 1, 100, 20)

    selected = movie_stats[
        movie_stats["rating_count"] >= minimum
    ]

    if keyword:
        selected = selected[
            selected["title"].str.contains(
                keyword, case=False, regex=False, na=False
            )
        ]

    selected = selected.sort_values(
        ["avg_rating", "rating_count"],
        ascending=[False, False]
    )
    st.dataframe(
        selected[
            ["movieId", "title", "genres",
             "rating_count", "avg_rating"]
        ].head(20),
        hide_index=True,
        use_container_width=True
    )

elif page == "个性化推荐":
    st.subheader("选择用户，推荐其尚未评分的电影")

    user_ids = (
        read_result("users.csv")["userId"]
        .astype(int)
        .tolist()
    )

    with st.form("recommendation_form"):
        user_id = st.selectbox("用户编号", user_ids)
        top_n = st.slider("推荐数量", 5, 20, 10)
        submitted = st.form_submit_button("生成推荐")

    if submitted:
        with st.spinner("正在加载 Spark 模型并计算推荐……"):
            spark, ratings, movies, model = get_backend()

            user_ratings = ratings.filter(
                F.col("userId") == int(user_id)
            )
            seen = user_ratings.select("movieId")

            # 从有模型因子的电影中，排除用户已评分的电影。
            candidates = (
                movies
                .select("movieId")
                .distinct()
                .join(seen, "movieId", "left_anti")
                .withColumn(
                    "userId", F.lit(int(user_id)).cast("int")
                )
            )

            recommendations = (
                model.transform(candidates)
                .join(movies, "movieId", "inner")
                .orderBy(
                    F.desc("prediction"), F.asc("movieId")
                )
                .limit(int(top_n))
                .select(
                    "movieId", "title", "genres", "prediction"
                )
            )
            recs = to_pandas(recommendations)

            history = to_pandas(
                user_ratings
                .join(movies, "movieId", "inner")
                .select("movieId", "title", "genres", "rating")
                .orderBy(F.desc("rating"), F.asc("movieId"))
            )

        # 验证推荐结果与该用户已评分电影没有交集。
        assert set(recs["movieId"]).isdisjoint(
            set(history["movieId"])
        ), "推荐结果包含用户已评分电影"

        st.success(
            f"用户 {user_id} 已有 {len(history)} 条评分；"
            f"生成 {len(recs)} 条推荐，已排除其已评分电影。"
        )

        st.subheader("推荐结果")
        st.dataframe(
            recs.rename(columns={"prediction": "模型预测分"}),
            hide_index=True,
            use_container_width=True
        )

        st.plotly_chart(
            px.bar(
                recs.sort_values("prediction"),
                x="prediction",
                y="title",
                orientation="h",
                title="推荐电影预测分"
            ),
            use_container_width=True
        )
        st.caption(
            "ALS 预测分用于排序，可能超出原始评分区间；"
            "历史评分数据不等同于完整观看记录。"
        )

        st.subheader("该用户的历史评分")
        st.dataframe(
            history,
            hide_index=True,
            use_container_width=True
        )

else:
    st.subheader("验证集参数比较")

    validation = read_result("validation.csv")
    st.dataframe(
        validation,
        hide_index=True,
        use_container_width=True
    )

    validation["方案"] = (
        "rank=" + validation["rank"].astype(str)
    )
    st.plotly_chart(
        px.bar(
            validation,
            x="方案",
            y="validation_rmse",
            title="验证集 RMSE，越低越好"
        ),
        use_container_width=True
    )

    st.write("选出的参数：")
    st.json(metrics["best_params"])

    st.subheader("独立测试集评估")
    comparison = pd.DataFrame({
        "模型": ["平均分基线", "ALS"],
        "RMSE": [
            metrics["baseline_test_rmse"],
            metrics["als_test_rmse"]
        ]
    })

    st.plotly_chart(
        px.bar(comparison, x="模型", y="RMSE"),
        use_container_width=True
    )

    left, right = st.columns(2)
    left.metric("ALS 测试 RMSE", f"{metrics['als_test_rmse']:.4f}")
    right.metric("测试集评估覆盖率", f"{metrics['test_coverage']:.2%}")

    st.write(
        f"训练集 {metrics['train_rows']:,} 条；"
        f"验证集 {metrics['validation_rows']:,} 条；"
        f"测试集 {metrics['test_rows']:,} 条；"
        f"实际评估 {metrics['test_evaluated_rows']:,} 条。"
    )

    st.caption(
        "参数通过验证集选择，测试集用于最终评估。"
        "推荐界面使用选定参数在全部有效评分上重新训练的模型。"
    )
