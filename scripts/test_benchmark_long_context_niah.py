#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and loopback-HTTP integration tests for scripts/benchmark_long_context_niah.py."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import random
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent


def _load_harness_module() -> Any:
    path = SCRIPT_DIR / "benchmark_long_context_niah.py"
    spec = importlib.util.spec_from_file_location("benchmark_long_context_niah", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


niah = _load_harness_module()


def _make_synthetic_books(count: int = 4, paragraphs_per_book: int = 120) -> list[niah.CorpusBook]:
    vocab = [
        "cathedral", "steamer", "parish", "harbour", "manuscript", "ledger",
        "carriage", "committee", "chronicle", "meadow", "voyage", "library",
        "lantern", "bridge", "correspondence", "governor", "merchant", "expedition",
    ]
    books: list[niah.CorpusBook] = []
    for b in range(count):
        rng = random.Random(1000 + b)
        paras = [
            f"Book {b} paragraph {p:04d}. " + " ".join(rng.choices(vocab, k=32)).capitalize() + "."
            for p in range(paragraphs_per_book)
        ]
        text = "\n\n".join(paras)
        books.append(
            niah.CorpusBook(
                book_id=f"synth_{b:02d}",
                title=f"Synthetic Chronicle Vol. {b + 1}",
                text=text,
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        )
    return books


class LongContextNiahUnitTests(unittest.TestCase):
    def test_s_niah_grading(self) -> None:
        exp = {"task": "s_niah", "target": "7491-3826", "entity": "Cobalt Sextant Archive"}
        self.assertTrue(niah.grade_response(exp, "7491-3826")["passed"])
        self.assertTrue(niah.grade_response(exp, "The code is 7491-3826.")["passed"])
        self.assertTrue(niah.grade_response(exp, "74913826")["passed"])
        # Reject wrong code or contradictory multiple codes.
        self.assertFalse(niah.grade_response(exp, "7491-3827")["passed"])
        self.assertFalse(niah.grade_response(exp, "7491-3826 or 1111-2222")["passed"])

    def test_mk_niah_grading_and_distractor_confusion(self) -> None:
        exp = {
            "task": "mk_niah",
            "target": "5918402",
            "target_key": "cobalt sextant",
            "distractor_codes": ["1112223", "4445556", "7778889"],
        }
        good = niah.grade_response(exp, "5918402")
        self.assertTrue(good["passed"])
        self.assertFalse(good["confused_with_distractor"])

        confused = niah.grade_response(exp, "4445556")
        self.assertFalse(confused["passed"])
        self.assertTrue(confused["confused_with_distractor"])
        self.assertEqual(confused["distractor_leakage"], 1)

        halluc = niah.grade_response(exp, "9999999")
        self.assertFalse(halluc["passed"])
        self.assertFalse(halluc["confused_with_distractor"])

        mixed = niah.grade_response(exp, "5918402, 1112223")
        self.assertFalse(mixed["passed"])
        self.assertTrue(mixed["confused_with_distractor"])

    def test_mv_niah_partial_recall_and_leakage(self) -> None:
        exp = {
            "task": "mv_niah",
            "targets": ["100001", "200002", "300003", "400004"],
            "target_depths": [0.10, 0.35, 0.65, 0.90],
            "target_key": "saffron orrery",
            "distractor_codes": ["900009", "800008"],
        }
        perfect = niah.grade_response(exp, "100001, 200002, 300003, 400004")
        self.assertTrue(perfect["passed"])
        self.assertEqual(perfect["needle_recall"], 1.0)
        self.assertEqual(perfect["per_needle_hits"], [True, True, True, True])
        self.assertEqual(perfect["distractor_leakage"], 0)

        partial = niah.grade_response(exp, "100001, 300003")
        self.assertFalse(partial["passed"])
        self.assertAlmostEqual(partial["needle_recall"], 0.5)
        self.assertEqual(partial["per_needle_hits"], [True, False, True, False])

        leaked = niah.grade_response(exp, "100001, 200002, 300003, 400004, 900009")
        self.assertFalse(leaked["passed"])
        self.assertEqual(leaked["needle_recall"], 1.0)
        self.assertEqual(leaked["distractor_leakage"], 1)
        self.assertTrue(leaked["confused_with_distractor"])

    def test_prose_niah_grading(self) -> None:
        exp = {
            "task": "prose_niah",
            "target": "behind the wainscot of the west conservatory",
            "anchors": ["wainscot", "west conservatory"],
        }
        self.assertTrue(niah.grade_response(exp, "Behind the wainscot of the west conservatory.")["passed"])
        self.assertTrue(niah.grade_response(exp, "The wainscot of the west conservatory")["passed"])
        self.assertFalse(niah.grade_response(exp, "behind the wainscot of the east garden")["passed"])
        # Reject verbose rambling passages even if anchors appear.
        verbose = " ".join(["word"] * 40) + " behind the wainscot of the west conservatory"
        self.assertFalse(niah.grade_response(exp, verbose)["passed"])

    def test_full_profile_symmetry_determinism_and_unique_prefixes(self) -> None:
        books = _make_synthetic_books(count=6, paragraphs_per_book=100)
        c1 = niah.build_profile_cases(profile="full", books=books, seed=42, wide_concurrency=20)
        c2 = niah.build_profile_cases(profile="full", books=books, seed=42, wide_concurrency=20)
        self.assertEqual(len(c1), 128)
        self.assertEqual([c.case_id for c in c1], [c.case_id for c in c2])
        self.assertEqual(len({c.case_id for c in c1}), 128)

        # Verify symmetric 32 prompts per task across 72 C1 + 48 Wide + 8 Thinking.
        by_mode: dict[str, int] = {}
        by_task: dict[str, int] = {}
        for c in c1:
            by_mode[c.mode] = by_mode.get(c.mode, 0) + 1
            by_task[c.task] = by_task.get(c.task, 0) + 1
        self.assertEqual(by_mode, {"c1_narrow": 72, "wide_dp_ep": 48, "c1_thinking": 8})
        self.assertEqual(by_task, {"s_niah": 32, "mk_niah": 32, "mv_niah": 32, "prose_niah": 32})

        # Every case must begin with a unique preamble line so prefix cache cannot collide.
        preambles = set()
        for c in c1[:16]:
            hs, _, _, titles = niah.build_haystack_slice(books, c.book_indices, c.start_char, 4096)
            prompt = niah.render_prompt(
                case_id=c.case_id,
                source_titles=titles,
                haystack=hs,
                placements=c.placements,
                question=c.question,
            )
            preambles.add(prompt.splitlines()[0])
        self.assertEqual(len(preambles), 16)

    def test_haystack_slicing_single_book_vs_wrap(self) -> None:
        books = _make_synthetic_books(count=2, paragraphs_per_book=40)
        single_len = len(books[0].text) // 2
        hs, single_book, wrapped, titles = niah.build_haystack_slice(books, [0, 1], 0, single_len)
        self.assertTrue(single_book)
        self.assertFalse(wrapped)
        self.assertEqual(len(titles), 1)
        self.assertGreaterEqual(len(hs), single_len)

        multi_len = int(len(books[0].text) * 1.4)
        _, single_book2, wrapped2, titles2 = niah.build_haystack_slice(books, [0, 1], 0, multi_len)
        self.assertFalse(single_book2)
        self.assertFalse(wrapped2)
        self.assertEqual(len(titles2), 2)

        huge_len = len(books[0].text) + len(books[1].text) + 5000
        _, single_book3, wrapped3, _ = niah.build_haystack_slice(books, [0, 1], 0, huge_len)
        self.assertFalse(single_book3)
        self.assertTrue(wrapped3)

    def test_statistical_helpers_and_logprob_summary(self) -> None:
        self.assertAlmostEqual(niah.mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(niah.mcnemar_exact_p(5, 5), 1.0)
        # 8 discordant all in one direction -> 2 * (1 / 256) = 0.0078125.
        self.assertAlmostEqual(niah.mcnemar_exact_p(8, 0), 2.0 / 256.0)
        self.assertAlmostEqual(niah.mcnemar_exact_p(0, 8), 2.0 / 256.0)

        lo, hi = niah.wilson_ci(48, 48)
        self.assertGreater(lo, 0.90)
        self.assertLessEqual(hi, 1.0)

        mean_d, t_val = niah.paired_t_stat([-0.2, -0.4, -0.3, -0.5])
        self.assertAlmostEqual(mean_d, -0.35)
        self.assertLess(t_val, -4.0)

        # Logprob extraction strips thinking tokens up to </think> in thinking mode.
        entries = [
            {"token": "Let", "logprob": -1.5, "top_logprobs": [{"token": "Let", "logprob": -1.5}, {"token": "I", "logprob": -2.0}]},
            {"token": "</think>", "logprob": -0.01, "top_logprobs": [{"token": "</think>", "logprob": -0.01}, {"token": " ", "logprob": -4.0}]},
            {"token": " ", "logprob": -0.02, "top_logprobs": [{"token": " ", "logprob": -0.02}, {"token": "\n", "logprob": -5.0}]},
            {"token": "5918", "logprob": -0.05, "top_logprobs": [{"token": "5918", "logprob": -0.05}, {"token": "4445", "logprob": -3.05}]},
        ]
        summary = niah.summarize_answer_logprobs(entries, is_thinking=True)
        self.assertEqual(summary["first_token"], "5918")
        self.assertAlmostEqual(summary["first_logprob"], -0.05)
        self.assertAlmostEqual(summary["first_margin"], 3.0)

    def test_prometheus_metrics_parsing_and_delta(self) -> None:
        m_before = niah.parse_prometheus_metrics(
            "# HELP flare_prefill_tokens_total help\n"
            "flare_prefill_tokens_total 1000\n"
            "flare_dp_ep_narrow_mode 1\n"
            "flare_dp_ep_narrow_policy_max_lanes 16\n"
            'flare_graph_gpu_nanoseconds_total{kind="prefill"} 1000000000\n'
            'flare_graph_gpu_nanoseconds_total{kind="decode"} 500000000\n'
            'flare_dp_ep_mode_transitions_total{transition="narrow_to_wide"} 0\n'
        )
        m_after = niah.parse_prometheus_metrics(
            "flare_prefill_tokens_total 525288\n"
            "flare_dp_ep_narrow_mode 0\n"
            "flare_dp_ep_narrow_policy_max_lanes 16\n"
            'flare_graph_gpu_nanoseconds_total{kind="prefill"} 11000000000\n'
            'flare_graph_gpu_nanoseconds_total{kind="decode"} 600000000\n'
            'flare_dp_ep_mode_transitions_total{transition="narrow_to_wide"} 1\n'
        )
        delta = niah.summarize_metrics_delta(m_before, m_after)
        self.assertEqual(delta["delta_prefill_tokens"], 524288.0)
        self.assertAlmostEqual(delta["delta_prefill_gpu_s"], 10.0)
        self.assertAlmostEqual(delta["delta_total_gpu_s"], 10.1)
        self.assertEqual(delta["narrow_mode_before"], 1.0)
        self.assertEqual(delta["narrow_mode_after"], 0.0)
        self.assertEqual(delta["delta_mode_transitions"]['flare_dp_ep_mode_transitions_total{transition="narrow_to_wide"}'], 1.0)

    def test_manifest_sha_mismatch_rejected_and_resume_idempotent(self) -> None:
        books = _make_synthetic_books(count=2, paragraphs_per_book=80)
        cases = niah.build_profile_cases(
            profile="smoke",
            books=books,
            seed=99,
            wide_concurrency=4,
            custom_lengths=[2048, 4096],
        )
        for c in cases:
            niah.calibrate_case_prompt(
                c,
                books,
                None,
                model_id="mock",
                max_model_len=1048576,
                use_count_tokens=False,
                chars_per_token_hint=4.0,
            )
        # Corrupt SHA-256 and confirm locked verification fails closed.
        cases[0].prompt_sha256 = "0" * 64
        with self.assertRaises(RuntimeError):
            niah.calibrate_case_prompt(
                cases[0],
                books,
                None,
                model_id="mock",
                max_model_len=1048576,
                use_count_tokens=False,
                chars_per_token_hint=4.0,
                locked_from_manifest=True,
            )

    def test_cli_self_test_and_compare_clean_teardown(self) -> None:
        script = str(SCRIPT_DIR / "benchmark_long_context_niah.py")
        proc = subprocess.run(
            [sys.executable, script, "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("SELF-TEST OK:", proc.stdout)
        self.assertNotIn("ConnectionResetError", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_truncated_sse_stream_and_count_tokens_failure_and_compare_sha_gate(self) -> None:
        class FaultyServer(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                return

            def do_GET(self) -> None:
                if self.path == "/metrics":
                    self.send_response(503)
                    self.send_header("Content-Length", "11")
                    self.end_headers()
                    self.wfile.write(b"unavailable")
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(n)
                if self.path == "/v1/messages/count_tokens":
                    self.send_response(500)
                    self.send_header("Content-Length", "10")
                    self.end_headers()
                    self.wfile.write(b"count fail")
                    return
                if self.path == "/v1/chat/completions":
                    # Pre-first-token SSE failure: HTTP 200 closed immediately with no [DONE] or finish_reason.
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FaultyServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            client = niah.FlareClient(f"http://127.0.0.1:{srv.server_address[1]}", timeout=5.0)
            metrics, merr = client.get_metrics()
            self.assertEqual(metrics, {})
            self.assertIsNotNone(merr)
            self.assertIn("503", merr)

            with self.assertRaises(RuntimeError):
                client.count_tokens("mock", "hello world")

            resp = client.stream_chat_completion(
                model_id="mock",
                user_content="hello",
                max_tokens=16,
                reasoning_effort="none",
            )
            self.assertIsNotNone(resp["error"])
            self.assertIn("Incomplete SSE stream", resp["error"])
        finally:
            srv.shutdown()
            srv.server_close()

        # compare_runs must fail closed on prompt_sha256 mismatch unless allow_sha_mismatch=True.
        base_sum = {
            "label": "base",
            "overall": {"n_errors": 0, "max_cached_tokens": 0},
            "phases": {},
            "records": [
                {"case_id": "c1", "phase": "p1", "task": "s_niah", "target_tokens": 262144, "primary_depth": 0.5, "prompt_sha256": "aaa", "passed": True, "per_needle_hits": [True], "expected": {}},
                {"case_id": "c2", "phase": "p1", "task": "s_niah", "target_tokens": 262144, "primary_depth": 0.5, "prompt_sha256": "bbb", "passed": True, "per_needle_hits": [True], "expected": {}},
            ],
        }
        cand_sum = {
            "label": "cand",
            "overall": {"n_errors": 0, "max_cached_tokens": 0},
            "phases": {},
            "records": [
                {"case_id": "c1", "phase": "p1", "task": "s_niah", "target_tokens": 262144, "primary_depth": 0.5, "prompt_sha256": "aaa", "passed": True, "per_needle_hits": [True], "expected": {}},
                {"case_id": "c2", "phase": "p1", "task": "s_niah", "target_tokens": 262144, "primary_depth": 0.5, "prompt_sha256": "ccc", "passed": False, "per_needle_hits": [False], "expected": {}},
            ],
        }
        with self.assertRaises(ValueError):
            niah.compare_runs(base_sum, cand_sum)
        comp, _ = niah.compare_runs(base_sum, cand_sum, allow_sha_mismatch=True)
        self.assertEqual(comp["n_paired_cases"], 1)
        self.assertEqual(comp["prompt_sha256_mismatches"], 1)

    def test_resume_and_wide_and_thinking_end_to_end(self) -> None:
        books = _make_synthetic_books(count=4, paragraphs_per_book=100)
        lock = threading.Lock()
        stats = {"calls": 0, "prefill_tok": 0, "gpu_ns": 0, "max_inflight": 0, "inflight": 0, "saw_thinking": 0}

        def solve_all_tasks(prompt: str) -> str:
            m_s = re.search(r"Archive is (\d{4}-\d{4})\.", prompt)
            if m_s and "verification code registered to" in prompt:
                return m_s.group(1)
            m_mk = re.search(r"registered specifically to the ([a-z]+ [a-z]+)\?", prompt)
            if m_mk:
                tkey = m_mk.group(1)
                for k, v in re.findall(r"serial code registered to the ([a-z]+ [a-z]+) is (\d{7})\.", prompt):
                    if k == tkey:
                        return v
            m_mv = re.search(r"four 6-digit pass numbers for the ([a-z]+ [a-z]+)", prompt)
            if m_mv:
                tkey = m_mv.group(1)
                vals = re.findall(rf"authorized pass number for the {re.escape(tkey)} is (\d{{6}})\.", prompt)
                return ", ".join(vals)
            m_p = re.search(r"instructing her to keep it ([^\.]+?) until the ", prompt)
            if m_p:
                return m_p.group(1)
            return "unknown"

        class MockServer(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                return

            def _chunk(self, b: bytes) -> None:
                self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    raw = json.dumps({"data": [{"id": "DeepSeek-V4.1-Flash", "max_model_len": 1048576}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == "/metrics":
                    with lock:
                        raw = (
                            f"flare_prefill_tokens_total {stats['prefill_tok']}\n"
                            f"flare_requests_completed_total {stats['calls']}\n"
                            "flare_dp_ep_narrow_policy_max_lanes 16\n"
                            f'flare_graph_gpu_nanoseconds_total{{kind="prefill"}} {stats["gpu_ns"]}\n'
                        ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode())
                if self.path == "/v1/messages/count_tokens":
                    raw = json.dumps({"input_tokens": max(1, len(body["messages"][0]["content"]) // 4)}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == "/v1/chat/completions":
                    prompt = body["messages"][0]["content"]
                    ptoks = max(1, len(prompt) // 4)
                    effort = body.get("reasoning_effort", "none")
                    with lock:
                        stats["inflight"] += 1
                        stats["max_inflight"] = max(stats["max_inflight"], stats["inflight"])
                        if effort != "none":
                            stats["saw_thinking"] += 1
                    try:
                        # Small delay so wide_dp_ep threads overlap concurrently.
                        import time
                        time.sleep(0.03)
                        ans = solve_all_tasks(prompt)
                        with lock:
                            stats["calls"] += 1
                            stats["prefill_tok"] += ptoks
                            stats["gpu_ns"] += 5_000_000
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        if effort != "none":
                            self._chunk(f'data: {json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "Scanning document."}, "finish_reason": None}]})}\n\n'.encode())
                        self._chunk(f'data: {json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ans}, "finish_reason": "stop"}]})}\n\n'.encode())
                        self._chunk(f'data: {json.dumps({"choices": [], "usage": {"prompt_tokens": ptoks, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}}})}\n\n'.encode())
                        self._chunk(b"data: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    finally:
                        with lock:
                            stats["inflight"] -= 1
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                cdir = tmp / "corpus"
                cdir.mkdir()
                for b in books:
                    (cdir / f"{b.book_id}.txt").write_text(b.text, encoding="utf-8")
                loaded_books = niah.load_corpus(corpus_dir=cdir)

                # Build a compact custom manifest covering ALL 3 modes (c1_narrow, wide_dp_ep, c1_thinking)
                # and ALL 4 tasks (s_niah, mk_niah, mv_niah, prose_niah) so every execution path is tested.
                rng = random.Random(123)
                manifest_cases: list[niah.CaseSpec] = []
                ord_i = 0
                for mode, phase, conc, effort, max_tok in (
                    ("c1_narrow", "c1_2k", 1, "none", 64),
                    ("wide_dp_ep", "wide_2k", 4, "none", 64),
                    ("c1_thinking", "c1_think_2k", 1, "low", 256),
                ):
                    for t_idx, task in enumerate(niah.TASKS):
                        ord_i += 1
                        pls, q, exp = niah.build_task_payload(task=task, primary_depth=0.5, rng=rng, prose_index=ord_i)
                        c = niah.CaseSpec(
                            case_id=f"{phase}__{task}__{ord_i:02d}",
                            phase=phase,
                            mode=mode,
                            task=task,
                            target_tokens=2048,
                            concurrency=conc,
                            reasoning_effort=effort,
                            max_tokens=max_tok,
                            primary_depth=0.5,
                            book_indices=[t_idx % len(loaded_books), (t_idx + 1) % len(loaded_books)],
                            start_char=ord_i * 512,
                            haystack_chars=7500,
                            single_book=True,
                            corpus_wrapped=False,
                            source_titles=[loaded_books[t_idx % len(loaded_books)].title],
                            placements=pls,
                            question=q,
                            expected=exp,
                        )
                        niah.calibrate_case_prompt(
                            c,
                            loaded_books,
                            None,
                            model_id="DeepSeek-V4.1-Flash",
                            max_model_len=1048576,
                            use_count_tokens=False,
                            chars_per_token_hint=4.0,
                        )
                        manifest_cases.append(c)
                man_path = tmp / "multi_mode_manifest.json"
                niah._save_manifest(man_path, manifest_cases, meta={"test": True})

                out1 = tmp / "run1"
                script = str(SCRIPT_DIR / "benchmark_long_context_niah.py")
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                cmd = [
                    sys.executable, script, "run",
                    "--url", url,
                    "--out-dir", str(out1),
                    "--label", "arm1",
                    "--manifest", str(man_path),
                    "--wide-concurrency", "4",
                    "--corpus-dir", str(cdir),
                    "--top-logprobs", "0",
                ]
                r1 = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(r1.returncode, 0, r1.stderr)
                calls_after_r1 = stats["calls"]
                self.assertEqual(calls_after_r1, 12)
                self.assertGreaterEqual(stats["max_inflight"], 2)
                self.assertEqual(stats["saw_thinking"], 4)
                s1 = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(s1["overall"]["n_passed"], 12)
                self.assertEqual(s1["overall"]["n_errors"], 0)
                self.assertEqual(s1["metrics_errors"], [])
                self.assertIn("calibration_method", s1["records"][0])
                self.assertIn("wide_2k", s1["phases"])
                self.assertIn("c1_think_2k", s1["phases"])

                # Re-running with --resume must execute 0 additional generation calls and preserve phase summaries.
                r2 = subprocess.run(cmd + ["--resume"], capture_output=True, text=True, check=False)
                self.assertEqual(r2.returncode, 0, r2.stderr)
                self.assertEqual(stats["calls"], calls_after_r1)
                s2 = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(len(s2["phases"]), 3)
                self.assertGreater(s2["phases"]["wide_2k"]["aggregate_prefill_tok_s"], 0.0)

                # Test `compare` CLI subcommand.
                md_out = tmp / "cmp.md"
                json_out = tmp / "cmp.json"
                rc = subprocess.run(
                    [
                        sys.executable, script, "compare",
                        "--base", str(out1),
                        "--cand", str(out1),
                        "--out", str(md_out),
                        "--json-out", str(json_out),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(rc.returncode, 0, rc.stderr)
                self.assertTrue(md_out.is_file())
                self.assertTrue(json_out.is_file())
                cmp_doc = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertEqual(cmp_doc["n_paired_cases"], 12)
                self.assertEqual(cmp_doc["prompt_sha256_mismatches"], 0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
