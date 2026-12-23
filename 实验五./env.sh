source "$HOME/movie_lab/.venv/bin/activate"

export SPARK_HOME="${SPARK_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v spark-submit)")")")}"

export JAVA_HOME="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")}"

export PYSPARK_PYTHON="$VIRTUAL_ENV/bin/python"
export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"

export SPARK_LOCAL_IP=127.0.0.1

export PYTHONPATH="$SPARK_HOME/python:$SPARK_HOME/python/lib/pyspark.zip"

for py4j_zip in "$SPARK_HOME"/python/lib/py4j-*.zip; do
    export PYTHONPATH="$PYTHONPATH:$py4j_zip"
done
