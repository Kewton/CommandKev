"""Black-box cases for scripts/agy-parallel.py.

Every case runs a copy of the script from a throwaway Git repository, with a
fake ``agy`` first on PATH and a throwaway HOME, so the real ``agy`` is never
started and no user configuration is read. The fake picks its behaviour from
the first word of the brief and records what the script's copy looked like
before it ran. One branch (a process group that survives even SIGKILL) cannot
be produced from outside, so that case calls ``run_job`` directly.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "agy-parallel.py"
ENV_ALLOWED = {
    "HOME",
    "PATH",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TERM",
}
# Added by the OS at exec time on macOS, not by the script.
OS_INJECTED = {"__CF_USER_TEXT_ENCODING"}

FAKE_AGY = r"""#!__PYTHON__
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

PYTHON = __PYTHON_REPR__
SOURCE = __SOURCE__
MARKER = Path(__MARKER__)
QUOTED = shlex.quote(str(MARKER))
FIFO = Path(__FIFO__)
HARDLINK = Path(__HARDLINK__)
OUTSIDE_DIR = Path(__OUTSIDE_DIR__)

args = sys.argv[1:]
brief = args[args.index("-p") + 1] if "-p" in args else ""
word = brief.split()[0] if brief.split() else "ok"

home = Path(os.environ["HOME"])
log = home / "calls"
log.mkdir(exist_ok=True)
(log / (str(os.getpid()) + ".start")).write_text(word)

before = sorted(os.listdir("."))
has_git = os.path.isdir(".git")
source_present = False
for root, _dirs, files in os.walk("."):
    for name in files:
        path = os.path.join(root, name)
        try:
            if os.path.islink(path):
                continue
            data = Path(path).read_bytes()
        except OSError:
            continue
        if SOURCE.encode() in data:
            source_present = True
nlinks = {}
for root, _dirs, files in os.walk("."):
    for name in files:
        path = os.path.join(root, name)
        try:
            nlinks[path] = os.lstat(path).st_nlink
        except OSError:
            pass
record = {
    "args": args,
    "cwd": os.getcwd(),
    "env": dict(os.environ),
    "start": time.time(),
    "files": before,
    "has_git": has_git,
    "source_present": source_present,
    "nlinks": nlinks,
}


def finish(code):
    record["end"] = time.time()
    (log / (str(os.getpid()) + ".json")).write_text(json.dumps(record))
    sys.exit(code)


def answer(text="answer\nDONE: ok", extra=None, code=0):
    payload = {"conversation_id": "c1", "status": "SUCCESS", "response": text}
    if extra:
        payload.update(extra)
    print(json.dumps(payload))
    finish(code)


if word == "hang":
    child = subprocess.Popen(
        [
            PYTHON,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
        ]
    )
    (log / "grandchild").write_text(str(child.pid))
    time.sleep(60)
if word == "bound":
    if "--print-timeout" not in args:
        time.sleep(60)
    time.sleep(float(args[args.index("--print-timeout") + 1].rstrip("s")))
    finish(1)
if word == "slow":
    time.sleep(1.0)
if word == "write":
    Path("stray.txt").write_text("x")
if word == "add":
    Path("added.txt").write_text("x")
if word == "edit":
    with Path("tracked.txt").open("a") as stream:
        stream.write("edited\n")
if word == "same_length_edit":
    Path("tracked.txt").write_bytes(b"TRACKED\n")
if word == "same_length_link":
    os.unlink("link.txt")
    os.symlink("target-b", "link.txt")
if word == "mode":
    os.chmod("tracked.txt", 0o600)
if word == "type":
    os.unlink("tracked.txt")
    os.mkdir("tracked.txt")
if word == "delete":
    os.unlink("tracked.txt")
if word == "symlink":
    os.unlink("tracked.txt")
    os.symlink(FIFO, "tracked.txt")
if word == "leak":
    os.symlink(FIFO, "leak")
if word == "hardlink":
    os.link(HARDLINK, "linked")
if word == "replace_copy":
    here = Path.cwd()
    work_dir = here.parent
    os.chdir(work_dir.parent)
    os.rename(work_dir / here.name, work_dir / (here.name + ".moved"))
    os.symlink(OUTSIDE_DIR, work_dir / here.name)
if word == "replace_parent":
    here = Path.cwd()
    work_dir = here.parent
    (OUTSIDE_DIR / here.name).mkdir(parents=True, exist_ok=True)
    (OUTSIDE_DIR / here.name / "outside-marker").write_text("x")
    os.chdir(work_dir.parent)
    moved = work_dir.parent / (work_dir.name + ".moved")
    os.rename(work_dir, moved)
    os.symlink(OUTSIDE_DIR, work_dir)
    record["moved"] = str(moved)
if word == "gitdir":
    os.makedirs(".git/hooks")
    Path(".git/config").write_text(
        "[core]\n\tfsmonitor = !touch " + QUOTED + "\n"
        "[filter \"leak\"]\n\tclean = touch " + QUOTED + "\n"
    )
    hook = Path(".git/hooks/pre-commit")
    hook.write_text("#!/bin/sh\ntouch " + QUOTED + "\n")
    hook.chmod(0o755)
    Path(".gitattributes").write_text("* filter=leak\n")
if word == "fail":
    finish(3)
if word == "garbage":
    print("not json")
    finish(0)
if word == "deny":
    answer(extra={"denied_actions": [{"action": "command", "display_name": "Bash"}]})
if word == "deny_notice":
    print(
        'jetski: no output produced - a tool required the "command" permission '
        "that headless mode cannot prompt for, so it was auto-denied.",
        file=sys.stderr,
    )
    answer()
if word == "deny_wrong":
    answer(extra={"denied_actions": "nope"})
if word == "error_status":
    print(json.dumps({"conversation_id": "c1", "status": "ERROR", "response": ""}))
    finish(0)
if word == "no_status":
    print(json.dumps({"conversation_id": "c1", "response": "x\nDONE: x"}))
    finish(0)
if word == "done_not_last":
    answer("DONE: ok\ntrailing")
if word == "trailing":
    answer("answer\nDONE: ok\n\n")
if word == "empty":
    answer("")
if word == "silent":
    answer("no closing line")
answer()
"""


@pytest.fixture
def world(tmp_path: Path):
    bin_dir, home, tmp = (tmp_path / name for name in ("bin", "home", "tmp"))
    for directory in (bin_dir, home, tmp):
        directory.mkdir()
    marker = tmp_path / "marker"
    fifo = tmp_path / "outside_fifo"
    os.mkfifo(fifo)
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("SECRET-OUTSIDE\n")
    outside_file.chmod(0o000)
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "outside-marker").write_text("outside\n")
    git = shutil.which("git")
    env = {
        "PATH": os.pathsep.join([str(bin_dir), str(Path(git).parent), "/usr/bin", "/bin"]),
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "GIT_CONFIG_NOSYSTEM": "1",
        "OPENAI_API_KEY": "must-not-reach-agy",
    }

    def make_repo(name: str = "repo", files: dict | None = None) -> Path:
        repo = tmp_path / name
        (repo / "scripts").mkdir(parents=True)
        (repo / "scripts" / "agy-parallel.py").write_text(SCRIPT.read_text())
        entries = (
            {
                "tracked.txt": "tracked\n",
                "scripts/run.txt": "run\n",
                "target-a": "a\n",
                "target-b": "b\n",
            }
            if files is None
            else files
        )
        if name == "repo":
            fake.write_text(
                FAKE_AGY.replace("__PYTHON_REPR__", repr(sys.executable))
                .replace("__PYTHON__", sys.executable)
                .replace("__SOURCE__", repr(str(repo)))
                .replace("__MARKER__", repr(str(marker)))
                .replace("__FIFO__", repr(str(fifo)))
                .replace("__HARDLINK__", repr(str(outside_file)))
                .replace("__OUTSIDE_DIR__", repr(str(outside_dir)))
            )
            fake.chmod(0o755)
        for relative, content in entries.items():
            target = repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        if name == "repo":
            os.symlink("target-a", repo / "link.txt")
        for args in (
            ["init", "-q"],
            ["add", "-A"],
            [
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.invalid",
                "commit",
                "-qm",
                "init",
            ],
        ):
            subprocess.run([git, "-C", str(repo), *args], check=True, env=env)
        return repo

    fake = bin_dir / "agy"
    repo = make_repo()
    (repo / ".env").write_text("SECRET=1\n")
    other = make_repo("other", {"other.txt": "other\n"})

    class World:
        def __init__(self):
            self.root = tmp_path
            self.calls = home / "calls"
            self.environment = env
            self.work = tmp
            self.home = home
            self.repo = repo
            self.other = other
            self.marker = marker
            self.fifo = fifo
            self.outside_file = outside_file
            self.outside_dir = outside_dir
            self.make_repo = make_repo

        def command(
            self,
            *words: str,
            repo: Path | None = None,
            out: Path | None = None,
            extra: tuple[str, ...] = (),
        ) -> list[str]:
            paths = []
            for index, word in enumerate(words):
                path = self.root / f"brief{index}.md"
                path.write_text(f"{word} please\n")
                paths.append(str(path))
            source = repo if repo is not None else self.repo
            return [
                sys.executable,
                str(source / "scripts" / "agy-parallel.py"),
                *paths,
                "--out",
                str(out if out is not None else self.root / "out"),
                *extra,
            ]

        def run(
            self,
            *words: str,
            repo: Path | None = None,
            extra: tuple[str, ...] = (),
            env_extra: dict | None = None,
            timeout: float = 60,
        ):
            return subprocess.run(
                self.command(*words, repo=repo, extra=extra),
                env={**self.environment, **(env_extra or {})},
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )

        def summary(self) -> list[dict]:
            return json.loads((self.root / "out" / "summary.json").read_text())

        def records(self) -> list[dict]:
            if not self.calls.exists():
                return []
            return [json.loads(path.read_text()) for path in self.calls.glob("*.json")]

        def starts(self) -> list[Path]:
            if not self.calls.exists():
                return []
            return list(self.calls.glob("*.start"))

    return World()


def alive(pid: int) -> bool:
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    return bool(state.stdout.strip()) and not state.stdout.strip().startswith("Z")


def test_answers_run_in_separate_clean_copies_with_a_reduced_environment(world):
    done = world.run("ok", "ok")
    assert done.returncode == 0, done.stderr
    assert [item["status"] for item in world.summary()] == ["ok", "ok"]
    records = world.records()
    assert len({record["cwd"] for record in records}) == 2
    for record in records:
        assert record["has_git"] is False
        assert ".git" not in record["files"]
        assert ".env" not in record["files"]
        assert record["source_present"] is False
        assert all(count == 1 for count in record["nlinks"].values())
        assert "OPENAI_API_KEY" not in record["env"]
        assert record["env"]["CM_RUN_ORIGIN"] == "schedule"
        assert set(record["env"]) <= ENV_ALLOWED | {"CM_RUN_ORIGIN"} | OS_INJECTED
        assert "--dangerously-skip-permissions" not in record["args"]
        assert record["args"][record["args"].index("--output-format") + 1] == "json"
        assert record["args"][record["args"].index("--mode") + 1] == "plan"
        assert record["args"][record["args"].index("--print-timeout") + 1] == "900s"
        assert not Path(record["cwd"]).exists()
    assert list(world.work.iterdir()) == []


@pytest.mark.parametrize("jobs, overlaps", [("2", True), ("1", False)])
def test_jobs_bounds_the_parallel_runs(world, jobs, overlaps):
    assert world.run("slow", "slow", extra=("--jobs", jobs)).returncode == 0
    first, second = sorted(world.records(), key=lambda record: record["start"])
    assert (second["start"] < first["end"]) is overlaps


@pytest.mark.parametrize(
    "word, status",
    [
        ("fail", "failed"),
        ("garbage", "bad_output"),
        ("silent", "no_done_line"),
        ("empty", "no_done_line"),
        ("done_not_last", "no_done_line"),
        ("deny", "denied"),
        ("deny_notice", "denied"),
        ("deny_wrong", "bad_output"),
        ("error_status", "failed"),
        ("no_status", "bad_output"),
        ("write", "modified_files"),
    ],
)
def test_an_unusable_answer_fails_the_run(world, word, status):
    done = world.run("ok", word)
    assert done.returncode == 1
    assert [item["status"] for item in world.summary()] == ["ok", status]
    if word == "write":
        assert (Path(world.summary()[1]["kept_clone"]) / "stray.txt").exists()


def test_ok_requires_the_success_status_and_a_final_done_line(world):
    done = world.run("trailing", "done_not_last")
    assert done.returncode == 1
    assert [item["status"] for item in world.summary()] == ["ok", "no_done_line"]


def test_a_denied_tool_request_is_a_distinct_non_ok_status(world):
    done = world.run("deny", "deny_notice")
    assert done.returncode == 1
    assert [item["status"] for item in world.summary()] == ["denied", "denied"]


def test_existing_result_fields_survive_every_parsed_status(world):
    done = world.run("ok", "silent", "deny", "error_status")
    assert done.returncode == 1
    summary = world.summary()
    assert [item["status"] for item in summary] == [
        "ok",
        "no_done_line",
        "denied",
        "failed",
    ]
    assert all(item.get("conversation_id") == "c1" for item in summary)
    result_file = json.loads((world.root / "out" / "02-brief1.json").read_text())
    assert result_file["conversation_id"] == "c1"
    assert result_file["response"] == "no closing line"


@pytest.mark.parametrize("word", ["edit", "mode", "type", "symlink", "add", "delete"])
def test_a_changed_copy_is_reported_as_modified_files_and_kept(world, word):
    done = world.run(word)
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "modified_files"
    kept = Path(result["kept_clone"])
    assert kept.exists()
    if word == "edit":
        assert "edited" in (kept / "tracked.txt").read_text()
    if word == "mode":
        assert stat.S_IMODE((kept / "tracked.txt").stat().st_mode) == 0o600
    if word == "type":
        assert (kept / "tracked.txt").is_dir()
    if word == "symlink":
        assert (kept / "tracked.txt").is_symlink()
        assert os.readlink(kept / "tracked.txt") == str(world.fifo)
    if word == "add":
        assert (kept / "added.txt").exists()
    if word == "delete":
        assert not (kept / "tracked.txt").exists()


def test_a_same_length_content_change_is_detected(world):
    # "tracked\n" and "TRACKED\n" have the same type, mode and size, so only a
    # content digest distinguishes them. Dropping the digest leaves this copy
    # unchanged and this case red.
    done = world.run("same_length_edit")
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "modified_files"
    kept = Path(result["kept_clone"])
    assert (kept / "tracked.txt").read_bytes() == b"TRACKED\n"
    assert (kept / "tracked.txt").stat().st_size == len(b"tracked\n")


def test_a_same_length_symlink_target_change_is_detected(world):
    # "target-a" and "target-b" are both links of the same mode and the same
    # target length, so only the recorded target distinguishes them. Dropping
    # the readlink target leaves this copy unchanged and this case red.
    done = world.run("same_length_link")
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "modified_files"
    kept = Path(result["kept_clone"])
    assert (kept / "link.txt").is_symlink()
    assert os.readlink(kept / "link.txt") == "target-b"
    assert len(os.readlink(kept / "link.txt")) == len("target-a")


def test_a_planted_git_directory_is_detected_and_its_commands_never_run(world):
    done = world.run("gitdir")
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "modified_files"
    kept = Path(result["kept_clone"])
    assert (kept / ".git" / "config").is_file()
    assert world.records()[0]["has_git"] is False
    assert not world.marker.exists()


def test_a_symlink_target_outside_the_copy_is_not_read(world):
    # The target is a FIFO: a scan that followed the link while hashing would
    # block until this run's timeout instead of finishing.
    done = world.run("leak", timeout=20)
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "modified_files"
    assert (Path(result["kept_clone"]) / "leak").is_symlink()


def test_a_hard_link_outside_the_copy_is_not_read(world):
    # The outside inode is not readable (mode 000), so a scan that opened it
    # would raise and land on scan_failed instead of modified_files.
    done = world.run("hardlink", timeout=20)
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "modified_files"
    linked = Path(result["kept_clone"]) / "linked"
    assert linked.exists()
    assert linked.stat().st_nlink == 2


def test_a_replaced_copy_directory_is_not_followed(world):
    done = world.run("replace_copy", timeout=20)
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "scan_failed"
    assert Path(result["kept_clone"]).is_symlink()
    assert (world.outside_dir / "outside-marker").exists()


def test_a_replaced_parent_directory_is_not_followed_or_deleted(world):
    done = world.run("replace_parent", timeout=20)
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "scan_failed"
    record = world.records()[0]
    moved = Path(record["moved"])
    assert (moved / "01-brief0" / "tracked.txt").exists()
    assert Path(result["kept_clone"]).parent.is_symlink()
    assert (world.outside_dir / "01-brief0" / "outside-marker").exists()


def test_timeout_ends_the_whole_process_group_and_escalates(world):
    done = world.run("hang", extra=("--timeout", "2"))
    assert done.returncode == 1
    assert world.summary()[0]["status"] == "timeout"
    assert not alive(int((world.calls / "grandchild").read_text()))


def test_the_time_bound_survives_a_killed_parent(world):
    process = subprocess.Popen(
        world.command("bound", extra=("--timeout", "2")),
        env=world.environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while not world.starts() and time.monotonic() < deadline:
        time.sleep(0.05)
    pid = int(world.starts()[0].stem)
    process.kill()
    process.wait(timeout=30)
    deadline = time.monotonic() + 20
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(pid)


def test_interrupt_ends_the_runs_and_starts_no_more(world):
    process = subprocess.Popen(
        world.command("hang", "ok", extra=("--jobs", "1")),
        env=world.environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    marker = world.calls / "grandchild"
    deadline = time.monotonic() + 30
    while not (marker.exists() and marker.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 130
    assert [item["status"] for item in world.summary()] == [
        "interrupted",
        "interrupted",
    ]
    assert not alive(int(marker.read_text()))
    assert len(world.starts()) == 1


@pytest.fixture
def launch_harness(tmp_path, monkeypatch):
    """Drive ``run_job`` directly and count the agent launches it starts.

    The black-box interrupt case cannot see a second launch: the fake is killed
    before it writes its ``.start`` record. This harness records the launch
    fact itself (each ``subprocess.Popen`` call), so a guard that is removed
    shows up as a counted launch instead of a missing, racy record.
    """
    spec = importlib.util.spec_from_file_location("agy_parallel_launch_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    tar_path = tmp_path / "source.tar"
    with tarfile.open(tar_path, "w") as archive:
        data = b"tracked\n"
        info = tarfile.TarInfo("tracked.txt")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    class Recorder:
        def __init__(self):
            self.calls = 0

        def Popen(self, *args, **kwargs):
            self.calls += 1
            raise OSError("the launch recorder refused the start")

    recorder = Recorder()
    monkeypatch.setattr(
        module,
        "subprocess",
        types.SimpleNamespace(Popen=recorder.Popen, DEVNULL=subprocess.DEVNULL),
    )
    options = types.SimpleNamespace(out=out, timeout=1.0)
    work_fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)

    def run(stop):
        return module.run_job(
            1,
            Path("brief.md"),
            "brief",
            options,
            "sha",
            work,
            work_fd,
            tar_path,
            stop,
        )

    harness = types.SimpleNamespace(module=module, recorder=recorder, run=run)
    try:
        yield harness
    finally:
        os.close(work_fd)


def test_no_agent_starts_when_the_signal_precedes_the_job(launch_harness):
    # The signal is already set when ``run_job`` is entered. Removing the
    # first guard lets setup run; removing the second guard too then lets the
    # launch through, which the recorder counts. Either guard alone still
    # stops it, so this case is red only when both guards are gone.
    stop = threading.Event()
    stop.set()
    result = launch_harness.run(stop)
    assert result["status"] == "interrupted"
    assert launch_harness.recorder.calls == 0


def test_no_agent_starts_when_the_signal_arrives_during_setup(launch_harness, monkeypatch):
    # The signal arrives after ``run_job``'s first guard has passed and before
    # ``run_agy`` asks. The pre-launch guard is the only one left; removing it
    # lets the launch reach the recorder.
    snapshot_at = launch_harness.module.snapshot_at
    stop = threading.Event()

    def snapshot_then_stop(root, name):
        entries = snapshot_at(root, name)
        stop.set()
        return entries

    monkeypatch.setattr(launch_harness.module, "snapshot_at", snapshot_then_stop)
    result = launch_harness.run(stop)
    assert result["status"] == "interrupted"
    assert launch_harness.recorder.calls == 0


def test_the_launch_recorder_counts_a_started_agent(launch_harness):
    # Positive control: with no signal the agent is launched once, so the
    # recorder above is proven to see a start rather than never firing.
    stop = threading.Event()
    launch_harness.run(stop)
    assert launch_harness.recorder.calls == 1


def test_user_git_settings_do_not_hide_a_change(world):
    (world.home / ".gitconfig").write_text("[status]\n\tshowUntrackedFiles = no\n")
    done = world.run("write", env_extra={"GIT_DIR": str(world.other / ".git")})
    assert done.returncode == 1
    result = world.summary()[0]
    assert result["status"] == "modified_files"
    record = world.records()[0]
    assert "tracked.txt" in record["files"]
    assert "other.txt" not in record["files"]


def test_a_tracked_dotenv_in_any_directory_is_refused(world):
    for name, relative in (
        ("root_env", ".env"),
        ("nested_env", "odd dir\nwith space/.env"),
    ):
        repo = world.make_repo(name, {"tracked.txt": "t\n", relative: "SECRET=1\n"})
        done = world.run("ok", repo=repo)
        assert done.returncode == 2, done.stderr
        assert "tracks a .env" in done.stderr
        assert world.starts() == []


@pytest.mark.parametrize(
    "extra, env_extra, code",
    [
        (("--jobs", "5"), None, 2),
        (("--jobs", "0"), None, 2),
        (("--rev", "no-such-revision"), None, 2),
        (("--repo", "OTHER"), None, 2),
        ((), {"CM_RUN_ORIGIN": "schedule"}, 33),
    ],
)
def test_a_refusal_starts_nothing(world, extra, env_extra, code):
    extra = tuple(str(world.other) if item == "OTHER" else item for item in extra)
    done = world.run("ok", extra=extra, env_extra=env_extra)
    assert done.returncode == code
    assert world.starts() == []


def test_empty_and_misplaced_briefs_are_refused(world):
    for content in ("", "-starts with a dash\n", "x" * 20_000):
        path = world.root / "bad.md"
        path.write_text(content)
        done = subprocess.run(
            [
                sys.executable,
                str(world.repo / "scripts" / "agy-parallel.py"),
                str(path),
                "--out",
                str(world.root / "out"),
            ],
            env=world.environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert done.returncode == 2, done.stderr
        assert world.starts() == []


def test_a_non_empty_output_directory_is_refused(world):
    out = world.root / "out"
    out.mkdir()
    (out / "old.txt").write_text("old\n")
    done = world.run("ok")
    assert done.returncode == 2
    assert "not an empty directory" in done.stderr
    assert world.starts() == []


def test_a_background_run_keeps_its_log_outside_the_result_directory(world):
    run = world.root / "run"
    run.mkdir()
    out = run / "out"
    log = run / "script.log"
    with log.open("wb") as handle:
        process = subprocess.Popen(
            world.command("ok", out=out),
            env=world.environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    assert process.wait(timeout=60) == 0
    assert (out / "summary.json").exists()
    assert "01-brief0: ok" in log.read_text()
    assert {path.name for path in out.iterdir()} == {
        "summary.json",
        "01-brief0.json",
        "01-brief0.stdout",
        "01-brief0.stderr",
    }


def test_an_unconfirmed_stop_keeps_the_copy_without_scanning(tmp_path, monkeypatch):
    # A process group that survives SIGKILL cannot be built from outside, so
    # this one branch is measured directly instead of through a fake process.
    spec = importlib.util.spec_from_file_location("agy_parallel_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    tar_path = tmp_path / "source.tar"
    with tarfile.open(tar_path, "w") as archive:
        data = b"original\n"
        info = tarfile.TarInfo("tracked.txt")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    def fake_run_agy(brief, cwd, prefix, timeout, stop):
        (Path(cwd) / "stray.txt").write_text("x")
        return {"status": "not_stopped", "detail": "still there"}

    monkeypatch.setattr(module, "run_agy", fake_run_agy)
    options = types.SimpleNamespace(out=out, timeout=1.0)
    work_fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY)
    try:
        result = module.run_job(
            1,
            Path("brief.md"),
            "brief",
            options,
            "sha",
            work,
            work_fd,
            tar_path,
            threading.Event(),
        )
    finally:
        os.close(work_fd)
    assert result["status"] == "not_stopped"
    assert (Path(result["kept_clone"]) / "stray.txt").exists()
