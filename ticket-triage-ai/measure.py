"""Десять новых ID, измерение только POST predict до чтения ответа."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from http_tools import call


def measure(base, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["run", "id", "status", "seconds", "pass"])
        writer.writeheader()
        for n in range(1, 11):
            _, ticket = call(base, "POST", "/tickets", dict(subject="Пароль", text="Сменить пароль"))
            start = perf_counter()
            try:
                status, _ = call(base, "POST", f"/tickets/{ticket['ticket_id']}/predict")
            except HTTPError as error:
                status = error.code
            except (URLError, TimeoutError):
                status = "network_error"
            seconds = perf_counter() - start
            writer.writerow(dict(run=n, id=ticket["ticket_id"], status=status, seconds=seconds,
                                 **{"pass": int(status == 200 and seconds <= 2)}))
            file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8013")
    parser.add_argument("--out", type=Path, default=Path("qa12/latency.csv"))
    args = parser.parse_args()
    measure(args.base, args.out)
