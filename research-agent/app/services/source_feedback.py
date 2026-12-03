from contextlib import contextmanager
import sqlite3
from pathlib import Path
from typing import Iterator
from urllib.parse import urlsplit

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class SourceFeedbackModel:
    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS source_feedback (
                    hostname TEXT PRIMARY KEY,
                    trusted INTEGER NOT NULL CHECK (trusted IN (0, 1)),
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @staticmethod
    def hostname(url: str) -> str:
        try:
            parsed = urlsplit(url)
        except ValueError as error:
            raise ValueError("Source feedback requires a valid HTTP or HTTPS URL.") from error
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Source feedback requires a valid HTTP or HTTPS URL.")
        return parsed.hostname.casefold().removeprefix("www.")

    def record(self, url: str, trusted: bool) -> dict[str, int | bool]:
        hostname = self.hostname(url)
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO source_feedback (hostname, trusted)
                VALUES (?, ?)
                ON CONFLICT(hostname) DO UPDATE SET
                    trusted = excluded.trusted,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (hostname, int(trusted)),
            )
        return self.status()

    def status(self) -> dict[str, int | bool]:
        hosts, labels = self._training_data()
        return {
            "labels": len(hosts),
            "trusted_labels": sum(labels),
            "untrusted_labels": len(labels) - sum(labels),
            "trained": len(hosts) >= 4 and len(set(labels)) == 2,
        }

    def predict(self, url: str) -> float | None:
        return self.predict_many([url])[url]

    def predict_many(self, urls: list[str]) -> dict[str, float | None]:
        if not urls:
            return {}
        hostnames = {url: self.hostname(url) for url in urls}
        hosts, labels = self._training_data()
        if len(hosts) < 4 or len(set(labels)) != 2:
            return {url: None for url in urls}

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=1,
        )
        features = vectorizer.fit_transform(hosts)
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=0,
        )
        classifier.fit(features, labels)
        probabilities = classifier.predict_proba(
            vectorizer.transform(list(hostnames.values()))
        )
        trusted_index = list(classifier.classes_).index(1)
        return {
            url: float(probabilities[index][trusted_index])
            for index, url in enumerate(hostnames)
        }

    def _training_data(self) -> tuple[list[str], list[int]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT hostname, trusted FROM source_feedback ORDER BY hostname"
            ).fetchall()
        return [row[0] for row in rows], [row[1] for row in rows]

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
