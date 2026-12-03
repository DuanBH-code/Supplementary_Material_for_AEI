from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from agent.trace_recorder import RoundTraceRecorder


class TraceRecorderTests(unittest.TestCase):
    def test_candidate_editor_records_complete_llm_and_tool_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorder = RoundTraceRecorder(Path(tmp), attempt=1)
            metadata = {"lc_agent_name": "code_editor_agent"}
            system_content = "system:" + "s" * 600
            user_content = "user:" + "u" * 600
            tool_args = {"replacement": "a" * 600}
            tool_input = {"request": "i" * 600}
            tool_output = {"result": "o" * 600}

            recorder.on_chat_model_start(
                {"kwargs": {"model": "test-model"}},
                [
                    [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": user_content},
                    ]
                ],
                run_id=uuid4(),
                metadata=metadata,
            )
            message = SimpleNamespace(
                content="final:" + "f" * 600,
                tool_calls=[{"name": "edit", "args": tool_args, "id": "call-1"}],
                usage_metadata={},
            )
            response = SimpleNamespace(
                generations=[[SimpleNamespace(message=message)]]
            )
            recorder.on_llm_end(response, run_id=uuid4(), metadata=metadata)
            tool_run_id = uuid4()
            recorder.on_tool_start(
                {"name": "edit"},
                "unused",
                run_id=tool_run_id,
                metadata=metadata,
                inputs=tool_input,
            )
            recorder.on_tool_end(tool_output, run_id=tool_run_id)

            events = [
                json.loads(line)
                for line in recorder.events_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

            self.assertEqual(
                events[0]["messages"],
                [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content},
                ],
            )
            self.assertEqual(events[1]["tool_calls"][0]["args"], tool_args)
            self.assertEqual(events[2]["input"], tool_input)
            self.assertEqual(events[3]["output"], tool_output)
            self.assertNotIn("artifact_sha256", json.dumps(events))


if __name__ == "__main__":
    unittest.main()
