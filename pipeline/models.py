from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fit_logistic(X_train, y_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, C=1.0)
    model.fit(X_train_s, y_train)
    return model, scaler, model.predict_proba(X_test_s)


def apply_pca(X_train, X_test, n_components=0.95):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_s)
    X_test_pca = pca.transform(X_test_s)

    return X_train_pca, X_test_pca, pca
