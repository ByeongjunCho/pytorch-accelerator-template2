import csv
from pathlib import Path


class CSVLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.fieldnames: list[str] = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as file:
                self.fieldnames = next(csv.reader(file), [])

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self._write_row({"step": step, **metrics})

    def log_epoch_metrics(self, metrics: dict[str, float], epoch: int, global_step: int) -> None:
        epoch_metrics = {f"epoch/{name}": value for name, value in metrics.items()}
        self._write_row({"step": global_step, "epoch": epoch, **epoch_metrics})

    def _write_row(self, row: dict[str, float | int]) -> None:
        new_fields = row.keys() - set(self.fieldnames)
        if self.fieldnames and not new_fields:
            with self.path.open("a", newline="", encoding="utf-8") as file:
                csv.DictWriter(file, fieldnames=self.fieldnames).writerow(row)
            return

        fields = [*self.fieldnames, *sorted(new_fields)]
        staged = self.path.with_suffix(".tmp")
        with staged.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            if self.fieldnames:
                with self.path.open(newline="", encoding="utf-8") as existing:
                    writer.writerows(csv.DictReader(existing))
            writer.writerow(row)
        staged.replace(self.path)
        self.fieldnames = fields

    def finish(self) -> None:
        pass
