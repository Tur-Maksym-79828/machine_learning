"""Student of about 100k parameters, with and without the teacher.

    python lab07/src/distill.py        (after pruning.py, which saves the teacher)
"""
import pandas as pd

from common import (RESULTS, STUDENT, accuracy, build_cnn, load_data,
                    load_model, parameters, predict, save_model, set_seeds, train)

SEEDS = [42, 43, 44]
EPOCHS, LR, T, ALPHA = 10, 1e-3, 4.0, 0.5


def main():
    data = load_data()
    teacher = load_model("baseline")
    logits = predict(teacher, data["train"][0]).clone()
    rows = []
    for seed in SEEDS:
        for name, soft in (("student_plain", None), ("student_distilled", logits)):
            set_seeds(seed)
            model = build_cnn(**STUDENT)
            train(model, data, EPOCHS, LR, seed=seed, teacher_logits=soft,
                  T=T, alpha=ALPHA, label=f"{name}_seed{seed}")
            if seed == 42:
                save_model(model, name, STUDENT)
            rows.append({"model": name, "seed": seed,
                         "parameters": parameters(model),
                         "val_accuracy": accuracy(model, data["val"]),
                         "test_accuracy": accuracy(model, data["test"]),
                         "agreement_with_teacher": (
                             predict(model, data["test"][0]).argmax(1)
                             == predict(teacher, data["test"][0]).argmax(1)
                         ).float().mean().item()})
            pd.DataFrame(rows).to_csv(RESULTS / "distillation.csv", index=False)
    print("DONE distillation")


if __name__ == "__main__":
    main()
