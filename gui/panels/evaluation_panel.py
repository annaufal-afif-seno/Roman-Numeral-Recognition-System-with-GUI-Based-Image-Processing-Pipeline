import json
import tkinter as tk

class EvaluationPanel(tk.LabelFrame):

    def __init__(self,parent):
        super().__init__(parent,text="ANN Evaluation")

        self.label = tk.Label(
            self,
            justify="left",
            font=("Consolas",10)
        )

        self.label.pack()

    def load_result(self,path):

        with open(path) as f:
            data=json.load(f)

        self.label.config(
            text=
            f"Accuracy  : {data['accuracy']:.4f}\n"
            f"Precision : {data['precision']:.4f}\n"
            f"Recall    : {data['recall']:.4f}\n"
            f"F1 Score  : {data['f1']:.4f}"
        )