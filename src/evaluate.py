from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import ARTICLES

def evaluate_model(model, x_test, y_test_onehot, y_test_labels):
    loss, acc = model.evaluate(x_test, y_test_onehot, verbose=0)
    print("Loss:", loss)
    print("Accuracy:", acc)

    y_pred = model.predict(x_test, verbose=0).argmax(axis=1)
    print(classification_report(y_test_labels, y_pred))

    return loss, acc, y_pred


def confusion_mat(y_true, y_pred, class_names=ARTICLES, normalize=False):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype("float32") / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,  
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.title("Matrice de confusion" + (" (normalisée)" if normalize else ""))
    plt.tight_layout()
    plt.show()
 
 