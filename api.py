import hmac
import json
import os
import threading

from http.server import BaseHTTPRequestHandler, HTTPServer

import backend

SUPPORTED = ("v4.40.2", "v5")


def analyze(question, code):
    source, target = SUPPORTED

    if code and question:
        try:
            calls = backend.extract_api_calls(code)

        except (SyntaxError, ValueError):
            return {
                "answer": "Invalid Python syntax. Please check your code.",
                "sources": [],
                "mode": "code+question"
            }

        if not calls:
            return {
                "answer": "No Python function calls were detected in the code.",
                "sources": [],
                "mode": "code+question"
            }

        queries = backend.build_retrieval_queries(
            calls, source, target
        )

        queries.append(question)

        candidates = backend.retrieve_multi_query(
            queries,
            source,
            target,
            k_per_query=10
        )

        docs = backend.rerank_documents(
            candidates,
            queries,
            source,
            target,
            k=8
        ) if candidates else []

        if not docs:
            return {
                "answer": "No documentation was retrieved.",
                "sources": [],
                "mode": "code+question"
            }

        prompt = (
            "Answer the user's question about this Python code. "
            "Preserve its structure and change only documented APIs.\n\n"
            f"User question:\n{question}\n\n"
            f"Python code:\n{code}"
        )

        answer = backend.generate_answer_v3(
            prompt,
            backend.build_context(docs),
            source,
            target
        )

        sources = list(dict.fromkeys(
            doc["source_url"] for doc in docs
        ))

        return {
            "answer": answer,
            "sources": sources,
            "mode": "code+question"
        }

    if code:
        return backend.run_assistant(
            code,
            input_type="code",
            from_version=source,
            to_version=target
        )

    return backend.run_assistant(
        question,
        input_type="question",
        from_version=source,
        to_version=target
    )


class MigrationAPI(BaseHTTPRequestHandler):

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        secret = os.environ.get("MIGRATION_API_KEY", "")
        supplied = self.headers.get("X-API-Key", "")

        return bool(secret) and hmac.compare_digest(
            secret,
            supplied
        )

    def do_GET(self):
        if not self.authorized():
            return self.send_json(
                {"error": "Unauthorized"}, 401
            )

        if self.path != "/health":
            return self.send_json(
                {"error": "Not found"}, 404
            )

        ready = all(
            hasattr(backend, key)
            for key in [
                "model",
                "combined_df",
                "combined_index",
                "generator"
            ]
        )

        self.send_json(
            {"status": "ready" if ready else "not initialized"},
            200 if ready else 503
        )

    def do_POST(self):
        if not self.authorized():
            return self.send_json(
                {"error": "Unauthorized"}, 401
            )

        if self.path != "/analyze":
            return self.send_json(
                {"error": "Not found"}, 404
            )

        try:
            size = int(
                self.headers.get("Content-Length", "0")
            )

            if not 0 < size <= 50000:
                return self.send_json(
                    {"error": "Invalid request size"}, 400
                )

            data = json.loads(
                self.rfile.read(size).decode("utf-8")
            )

            if not isinstance(data, dict):
                return self.send_json(
                    {"error": "Expected a JSON object"}, 400
                )

            source = data.get("from_version", "v4.40.2")
            target = data.get("to_version", "v5")

            if (source, target) != SUPPORTED:
                return self.send_json(
                    {"error": "Unsupported version combination"}, 400
                )

            question = data.get("question", "")
            code = data.get("code", "")

            if (
                not isinstance(question, str)
                or not isinstance(code, str)
            ):
                return self.send_json(
                    {"error": "Question and code must be strings"}, 400
                )

            question = question.strip()
            code = code.strip()

            if not question and not code:
                return self.send_json(
                    {"error": "Enter a question or Python code"}, 400
                )

            if len(question) + len(code) > 12000:
                return self.send_json(
                    {"error": "Input is too long"}, 400
                )

            result = analyze(question, code)
            self.send_json(result)

        except (ValueError, UnicodeDecodeError):
            self.send_json(
                {"error": "Invalid JSON request"}, 400
            )

        except Exception as error:
            print("API error:", repr(error))
            self.send_json(
                {"error": "Migration analysis failed"}, 500
            )


def start_api(port=8766):
    if not os.environ.get("MIGRATION_API_KEY"):
        raise RuntimeError(
            "Set MIGRATION_API_KEY before starting the API."
        )

    server = HTTPServer(
        ("127.0.0.1", port),
        MigrationAPI
    )

    thread = threading.Thread(
        target=server.serve_forever,
        daemon=True
    )

    thread.start()

    print(f"Migration API running on port {port}")

    return server
