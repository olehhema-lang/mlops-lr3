from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Model, Output

IMAGE = "python:3.11-slim"
PACKAGES = ["pandas==2.2.3", "scikit-learn==1.5.2"]


@dsl.component(base_image=IMAGE, packages_to_install=PACKAGES)
def download_and_merge_csv(url: str, output_csv: Output[Dataset]):
    import glob
    import urllib.request
    import zipfile

    import pandas as pd

    urllib.request.urlretrieve(url, "dataset.zip")
    with zipfile.ZipFile("dataset.zip") as z:
        z.extractall("data")
    files = glob.glob("data/*.csv")
    df = pd.concat([pd.read_csv(f) for f in files])
    df.to_csv(output_csv.path, index=False)
    print("Files:", files)
    print("Rows:", len(df))


@dsl.component(base_image=IMAGE, packages_to_install=PACKAGES)
def train(data: Input[Dataset], model: Output[Model]):
    import joblib
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(data.path)
    x = df.drop(columns=["Id", "Species"])
    y = df["Species"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    print("Accuracy:", clf.score(x_test, y_test))
    joblib.dump(clf, model.path)


@dsl.component(base_image=IMAGE, packages_to_install=PACKAGES)
def predict(model: Input[Model]):
    import joblib
    import pandas as pd

    clf = joblib.load(model.path)
    sample = pd.DataFrame(
        [[5.1, 3.5, 1.4, 0.2]],
        columns=["SepalLengthCm", "SepalWidthCm",
                 "PetalLengthCm", "PetalWidthCm"])
    print("Prediction:", clf.predict(sample)[0])


@dsl.pipeline(name="iris-pipeline")
def iris_pipeline(
        url: str = "https://www.kaggle.com/api/v1/datasets/download/saurabh00007/iriscsv"):
    data = download_and_merge_csv(url=url)
    model = train(data=data.outputs["output_csv"])
    predict(model=model.outputs["model"])


compiler.Compiler().compile(iris_pipeline, "pipeline.yaml")
