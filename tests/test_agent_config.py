"""Runs the config-building and agent steps of action.yml with dummy values.

Runs on Linux with bash, git, jq and PyYAML:  python3 tests/test_agent_config.py

Masker below models actions/runner: workflow commands are read one output line at a
time, and each mask also covers its trimmed lines and a few encoded forms.
"""

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
import urllib.parse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
STEPS = {s["name"]: s for s in yaml.safe_load((ROOT / "action.yml").read_text("utf-8"))["runs"]["steps"]}
BUILD = STEPS["Build agent config"]
RUN = STEPS["Run refactoring agent"]


class Masker:
    def __init__(self, track_commands=True):
        self.values = set()
        self.from_commands = Masker(track_commands=False) if track_commands else None

    def add(self, value):
        for item in [value, *(line.strip() for line in re.split(r"[\r\n]", value))]:
            if not item:
                continue
            encoded = [
                item,
                json.dumps(item, ensure_ascii=False)[1:-1],
                item.replace('"', '\\"'),
                item.replace("'", "''"),
                urllib.parse.quote(item, safe=""),
                base64.b64encode(item.encode()).decode(),
            ]
            if len(item) > 8 and item[0] == item[-1] == '"':
                encoded.append(item[1:-1])
            self.values.update(encoded)

    def mask(self, text):
        hidden = [False] * len(text)
        for value in self.values:
            for match in re.finditer(f"(?={re.escape(value)})", text):
                hidden[match.start() : match.start() + len(value)] = [True] * len(value)
        out = []
        for index, char in enumerate(text):
            if not hidden[index]:
                out.append(char)
            elif index == 0 or not hidden[index - 1]:
                out.append("***")
        return "".join(out)

    def process_output(self, output, log):
        for line in output.splitlines():
            command = line.lstrip()
            if command.startswith("::add-mask::"):
                data = command[len("::add-mask::") :]
                value = data.replace("%0D", "\r").replace("%0A", "\n").replace("%25", "%")
                self.add(value)
                self.from_commands.add(value)
            else:
                log.append(self.mask(line))


def render(env, inputs, outputs, context):
    def lookup(match):
        name = match.group(1)
        if name.startswith("inputs."):
            return inputs.get(name[len("inputs.") :], "")
        if name.startswith("steps.agent_config.outputs."):
            return outputs.get(name.rsplit(".", 1)[1], "")
        return context.get(name, "")

    return {key: re.sub(r"\$\{\{\s*(.*?)\s*\}\}", lookup, str(value)) for key, value in env.items()}


def read_outputs(text):
    outputs, lines = {}, iter(text.splitlines())
    for line in lines:
        if "<<" in line:
            key, delimiter = line.split("<<", 1)
            outputs[key] = "\n".join(iter(lambda: next(lines), delimiter))
        elif "=" in line:
            key, value = line.split("=", 1)
            outputs[key] = value
    return outputs


class AgentConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def bash(self, script, env, cwd):
        path = self.tmp / "step.sh"
        path.write_text(script, "utf-8", newline="\n")
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(path)],
            cwd=cwd,
            env={"PATH": os.environ["PATH"], **env},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        return result.stdout

    def make_repository(self):
        git_env = {"HOME": str(self.tmp), "GIT_CONFIG_NOSYSTEM": "1"}
        self.bash(
            "git init -q -b main work && cd work && "
            "git -c user.name=t -c user.email=t@example.invalid commit -q --allow-empty -m base && "
            "git clone -q --bare . ../server/owner/repo.git",
            git_env,
            self.tmp,
        )
        return self.tmp / "work", git_env

    def run_steps(self, inputs, model, step_env=None):
        """Returns the masker, the visible log and what the agent process received."""
        step_env = step_env or {}
        work, git_env = self.make_repository()
        runner_temp = self.tmp / "runner-temp"
        capture = self.tmp / "capture"
        agent = runner_temp / "refactoring-agent" / "refactoring-agent"
        agent.parent.mkdir(parents=True)
        capture.mkdir()
        agent.write_text(
            "#!/usr/bin/env bash\n"
            'printf \'%s\' "$CS_AGENT_CONFIG" > "$CAPTURE/config.json"\n'
            'cp opencode.json "$CAPTURE/"\n',
            newline="\n",
        )
        agent.chmod(0o755)

        inputs = {"print_logs": "false", "pr_number": "7", "model": model, "command": "x", **inputs}
        context = {
            "github.repository": "owner/repo",
            "steps.pr.outputs.base_ref": "main",
            "steps.pr.outputs.run_url": "https://example.invalid/run/1",
            **{f"env.{key}": value for key, value in step_env.items()},
        }
        masker = Masker()
        for name in ("codescene_token", "github_token", "anthropic_api_key", "opencode_auth_json"):
            masker.add(inputs.get(name, "").strip())

        log = []
        common = {**git_env, "RUNNER_TEMP": str(runner_temp)}
        output_file = self.tmp / "github-output"
        output_file.touch()

        build_env = render(BUILD["env"], inputs, {}, context)
        log.extend(masker.mask(f"  {k}: {v}") for k, v in build_env.items())
        masker.process_output(
            self.bash(BUILD["run"], {**common, **build_env, "GITHUB_OUTPUT": str(output_file)}, work),
            log,
        )
        outputs = read_outputs(output_file.read_text("utf-8"))

        run_env = render(RUN["env"], inputs, outputs, context)
        log.extend(masker.mask(f"  {k}: {v}") for k, v in run_env.items())
        masker.process_output(
            self.bash(
                RUN["run"],
                {
                    **common,
                    **run_env,
                    "CAPTURE": str(capture),
                    "GITHUB_SERVER_URL": str(self.tmp / "server"),
                    "GITHUB_REPOSITORY": context["github.repository"],
                },
                work,
            ),
            log,
        )

        received = {
            "config": json.loads((capture / "config.json").read_text("utf-8")),
            "opencode": json.loads((capture / "opencode.json").read_text("utf-8")),
        }
        self.assertEqual(list(runner_temp.glob("agent-config.*")), [], "config file left behind")
        return masker, "\n".join(log), received

    def assert_hidden(self, masker, log, secrets):
        self.assertNotIn("codescene_access_token", log, "agent config was printed")
        for secret in secrets:
            for part in secret.split("\n"):
                self.assertNotIn(part, log)
            self.assertNotIn(secret, masker.mask(f"value={secret};"))
        ordinary = 'ordinary { "type": "api" } [oauth] 0 true'
        self.assertEqual(masker.from_commands.mask(ordinary), ordinary, "a step masked ordinary text")

    def inputs(self, auth_json, **extra):
        return {
            "codescene_token": "dummy-codescene-token",
            "github_token": "dummy-github-token",
            "opencode_auth_json": auth_json,
            **extra,
        }

    def test_compact_auth_json_with_string_entry(self):
        auth = '{"model_api":"dummy-meta-key-0001"}'
        masker, log, received = self.run_steps(
            self.inputs(auth, anthropic_api_key="dummy-anthropic-key"), "model_api/muse-spark"
        )
        self.assert_hidden(
            masker,
            log,
            ["dummy-codescene-token", "dummy-github-token", "dummy-anthropic-key", "dummy-meta-key-0001"],
        )
        provider = received["config"]["provider"]
        self.assertEqual(
            json.loads(provider["opencode_auth_json"]),
            {"model_api": {"type": "api", "key": "dummy-meta-key-0001"}},
        )
        self.assertEqual(provider["anthropic_api_key"], "dummy-anthropic-key")
        self.assertEqual(received["config"]["ci"]["github"]["token"], "dummy-github-token")
        self.assertEqual(
            received["opencode"]["provider"]["model_api"]["options"]["apiKey"], "dummy-meta-key-0001"
        )

    def test_multi_line_auth_json_with_oauth_entry(self):
        auth = """{
    "cloudflare-workers-ai": {
        "key": "dummy-cf-key-0002",
        "type": "api"
    },
    "github-copilot": {"type": "oauth", "access": "dummy-access-0003",
        "refresh": "dummy%25refresh%0A-0004", "expires": 0,
        "extra": {"tokens": ["dummy-nested-0005", "dummy-first-0006\\ndummy-second-0007"]}}
}"""
        masker, log, received = self.run_steps(
            self.inputs(auth), "cloudflare-workers-ai/model", {"CLOUDFLARE_ACCOUNT_ID": "account"}
        )
        self.assert_hidden(
            masker,
            log,
            [
                "dummy-cf-key-0002",
                "dummy-access-0003",
                "dummy%25refresh%0A-0004",
                "dummy-nested-0005",
                "dummy-first-0006\ndummy-second-0007",
            ],
        )
        self.assertEqual(json.loads(received["config"]["provider"]["opencode_auth_json"]), json.loads(auth))
        self.assertEqual(
            received["opencode"]["provider"]["cloudflare-workers-ai"]["options"]["apiKey"],
            "dummy-cf-key-0002",
        )

    def test_auth_value_that_is_not_json(self):
        masker, log, received = self.run_steps(self.inputs("dummy-not-json-0008"), "model_api/muse-spark")
        self.assert_hidden(masker, log, ["dummy-not-json-0008"])
        self.assertEqual(received["config"]["provider"]["opencode_auth_json"], "dummy-not-json-0008")

    def test_config_file_is_removed_when_reading_it_fails(self):
        config_file = self.tmp / "agent-config.unread"
        config_file.write_text("{}", "utf-8")
        failing_cat = self.tmp / "cat"
        failing_cat.write_text("#!/usr/bin/env bash\nexit 1\n", newline="\n")
        failing_cat.chmod(0o755)
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", RUN["run"]],
            cwd=self.tmp,
            env={
                "PATH": f"{self.tmp}{os.pathsep}{os.environ['PATH']}",
                "CS_AGENT_CONFIG_FILE": str(config_file),
            },
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(config_file.exists(), "config file left behind")

    def test_console_key_derived_from_step_env(self):
        masker, log, received = self.run_steps(
            self.inputs(""),
            "console-fireworks-ai/auto",
            {"OPENCODE_API_KEY": "dummy-console-\r\nkey-0009"},
        )
        key = received["opencode"]["provider"]["console-fireworks-ai"]["options"]["apiKey"]
        self.assertEqual(key, "dummy-console-key-0009")
        self.assertNotIn(key, masker.mask(f"value={key};"))
        self.assertEqual(received["config"]["provider"], {})


if __name__ == "__main__":
    unittest.main()
