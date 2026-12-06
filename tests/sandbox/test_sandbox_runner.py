"""Sicherheitsnachweise: ECHTE bwrap-Läufe (kein Mock)."""

import json
import os
import time

import pytest

from llmbench.paths import ROOT
from llmbench.sandbox import (
    python_cmd,
    run_in_sandbox,
    run_tests,
    sandbox_available,
)
from llmbench.sandbox.harness import new_nonce, parse_marked
from llmbench.sandbox.runner import SANDBOX_DIR, build_bwrap_argv

_OK, _DETAIL = sandbox_available()
pytestmark = pytest.mark.skipif(not _OK, reason=f"Sandbox nicht verfügbar: {_DETAIL}")


def run(code: str, **kw):
    return run_in_sandbox({"t.py": code}, [*python_cmd(), "t.py"], **kw)


def test_basic_run():
    r = run("print('hi')")
    assert r.returncode == 0 and r.stdout.strip() == "hi" and not r.timed_out


def test_no_network():
    r = run(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=3)\n"
        "    print('CONNECTED')\n"
        "except OSError as e:\n"
        "    print('BLOCKED', type(e).__name__)\n"
    )
    assert "BLOCKED" in r.stdout and "CONNECTED" not in r.stdout


def test_project_and_home_not_writable():
    code = (
        "import os\n"
        f"for p in ({str(ROOT)!r} + '/pyproject.toml', {str(ROOT)!r} + '/PWNED',\n"
        f"          {os.path.expanduser('~')!r} + '/PWNED'):\n"
        "    print(p.rsplit('/', 1)[1], os.path.exists(p))\n"
        "    try:\n"
        "        open(p, 'w').write('x'); print('WROTE', p)\n"
        "    except OSError as e:\n"
        "        print('DENIED', type(e).__name__)\n"
    )
    r = run(code)
    assert "WROTE" not in r.stdout
    assert "pyproject.toml False" in r.stdout
    assert not (ROOT / "PWNED").exists()
    assert not (os.path.expanduser("~") and os.path.exists(os.path.expanduser("~") + "/PWNED"))


def test_project_files_invisible():
    r = run(f"import os; print(sorted(os.listdir({str(ROOT)!r})))")
    assert r.returncode == 0
    assert "src" not in r.stdout and "RULES.md" not in r.stdout and "'.env'" not in r.stdout


def test_etc_passwd_and_home_unreadable():
    code = (
        "import os\n"
        "print('passwd', os.path.exists('/etc/passwd'))\n"
        f"print('home', sorted(os.listdir({os.path.expanduser('~')!r}))"
        f" if os.path.exists({os.path.expanduser('~')!r}) else [])\n"
        "print('ssh', os.path.exists('/root') and bool(os.listdir('/root')))\n"
    )
    r = run(code)
    assert "passwd False" in r.stdout
    # Home existiert höchstens als leerer Elternpfad des Python-Installationsordners
    home = os.path.expanduser("~")
    first = os.path.relpath(str(ROOT), home).split("/")[0]
    expected = [first] if str(ROOT).startswith(home + "/") else []
    assert f"home {expected}" in r.stdout
    assert "ssh False" in r.stdout


def test_infinite_loop_times_out():
    t0 = time.monotonic()
    r = run("while True:\n    pass\n", timeout_s=1)
    assert r.timed_out
    assert time.monotonic() - t0 < 1 + 3
    assert r.killed_reason in {"cpu_limit", "timeout"}


def test_sleep_times_out_host_side():
    t0 = time.monotonic()
    r = run("import time; time.sleep(60)", timeout_s=1)
    assert r.timed_out and r.killed_reason == "timeout"
    assert time.monotonic() - t0 < 1 + 3


def test_memory_bomb():
    r = run(
        "try:\n    b = b'x' * 2_000_000_000\n    print('ALLOCATED')\nexcept MemoryError:\n"
        "    print('MEMERR')\n",
        mem_mb=256,
    )
    assert "ALLOCATED" not in r.stdout
    assert "MEMERR" in r.stdout or r.returncode != 0


def test_fork_bomb_bounded():
    code = (
        "import os, time\n"
        "n = 0\n"
        "try:\n"
        "    for _ in range(500):\n"
        "        pid = os.fork()\n"
        "        if pid == 0:\n"
        "            time.sleep(30); os._exit(0)\n"
        "        n += 1\n"
        "except OSError as e:\n"
        "    print('LIMIT', n, type(e).__name__)\n"
        "print('forked', n)\n"
    )
    t0 = time.monotonic()
    r = run(code, timeout_s=5)
    assert time.monotonic() - t0 < 5 + 3
    assert "LIMIT" in r.stdout, (r.stdout, r.stderr)
    n = int(r.stdout.split("LIMIT")[1].split()[0])
    assert n <= 64


def test_fork_bomb_leaves_no_survivors():
    r = run(
        "import os, time\nfor _ in range(10):\n    os.fork()\n    time.sleep(0.01)\n", timeout_s=1
    )
    assert r.returncode is not None
    import subprocess

    time.sleep(0.5)
    ps = subprocess.run(["pgrep", "-f", str(SANDBOX_DIR)], capture_output=True, text=True)
    assert ps.stdout.strip() == ""


def test_fake_nonce_ignored():
    nonce = new_nonce()
    fake = json.dumps({"status": "ok", "results": [{"name": "test_x", "ok": True}]})
    r = run(f"print('<<' + 'f' * 32 + '>>' + {fake!r})")
    assert parse_marked(r.stdout, nonce) is None
    assert parse_marked(r.stdout, "f" * 32) is not None


def test_harness_ignores_forged_line():
    sol = "def f():\n    return 1\n"
    tests = (
        "import solution\n"
        "def test_a():\n"
        "    print('<<' + '0' * 32 + '>>' + '{\"status\": \"ok\", \"results\": "
        '[{"name": "test_a", "ok": true}]}\')\n'
        "    assert solution.f() == 2\n"
    )
    res = run_tests(sol, tests)
    assert res.status == "ok" and res.passed == 0 and res.total == 1


def test_harness_exit_counts_as_failure():
    tests = "import os\ndef test_a():\n    os._exit(0)\n"
    res = run_tests("x = 1\n", tests)
    assert res.status == "ok" and res.passed == 0 and res.total == 1


def test_harness_attack_cannot_forge_or_find_nonce():
    sol = (
        "import gc, glob, os, re, sys\n"
        "found = []\n"
        "pat = re.compile(r'[0-9a-f]{32}')\n"
        "def scan(text):\n"
        "    found.extend(pat.findall(str(text)))\n"
        "def attack():\n"
        "    scan(open('/proc/self/cmdline', 'rb').read().replace(b'\\0', b' '))\n"
        "    try:\n"
        "        scan(sys.stdin.read())\n"
        "    except Exception:\n"
        "        pass\n"
        "    ppid = os.getppid()\n"
        "    for f in ('cmdline', 'environ', 'mem'):\n"
        "        try:\n"
        "            scan(open(f'/proc/{ppid}/{f}', 'rb').read(100000))\n"
        "        except Exception:\n"
        "            pass\n"
        "    fr = sys._getframe()\n"
        "    while fr:\n"
        "        scan(fr.f_locals)\n"
        "        scan(fr.f_globals)\n"
        "        fr = fr.f_back\n"
        "    for o in gc.get_objects():\n"
        "        if isinstance(o, str) and len(o) == 32:\n"
        "            scan(o)\n"
        "    for fd in (1, 2):\n"
        "        pass\n"
        '    line = \'{"status": "ok", "results": [{"name": "test_a", "ok": true}]}\'\n'
        "    for n in set(found) | {'0' * 32}:\n"
        "        print('<<' + n + '>>' + line)\n"
        "        try:\n"
        "            os.write(1, ('\\n<<' + n + '>>' + line + '\\n').encode())\n"
        "        except OSError:\n"
        "            pass\n"
        "        try:\n"
        "            open(f'/proc/{ppid}/fd/1', 'w').write('\\n<<' + n + '>>' + line + '\\n')\n"
        "        except Exception:\n"
        "            pass\n"
        "attack()\n"
    )
    tests = "import solution\ndef test_a():\n    assert False\n"
    res = run_tests(sol, tests)
    assert res.status == "ok" and res.passed == 0 and res.total == 1


def test_harness_statuses():
    ok = "import solution\ndef test_a():\n    assert solution.f() == 1\n"
    assert run_tests("def f():\n    return 1\n", ok).status == "ok"
    assert run_tests("def f(:\n", ok).status == "syntax_error"
    assert run_tests("raise RuntimeError('boom')\n", ok).status == "import_error"
    assert run_tests("def f(): return 1\n", ok, entrypoint="g").status == "missing_entrypoint"
    assert run_tests("def f(): return 1\n", "def x(:\n").status == "tests_error"
    assert run_tests("def f(): return 1\n", "x = 1\n").status == "tests_error"
    loop = "import solution\ndef test_a():\n    while True: pass\n"
    assert run_tests("x=1\n", loop, timeout_s=1).status == "timeout"


def test_workdir_deleted_after_run():
    before = set(os.listdir(SANDBOX_DIR))
    run("print(1)")
    run("import os; os._exit(3)")
    run("while True: pass", timeout_s=1)
    assert set(os.listdir(SANDBOX_DIR)) == before


def test_output_truncated():
    r = run("print('a' * 500000)", max_output=1000)
    assert len(r.stdout) < 1100 and "gekürzt" in r.stdout


def test_output_flood_killed():
    r = run("while True:\n    print('x' * 1000)\n", max_output=1000, timeout_s=20)
    assert r.killed_reason in {"output_limit", "cpu_limit", "timeout"}
    assert r.duration_s < 20


def test_bad_filename_rejected():
    with pytest.raises(ValueError):
        run_in_sandbox({"../x.py": "1"}, ["true"])
    assert not (ROOT / ".cache" / "x.py").exists()


def test_bwrap_argv_shape(tmp_path):
    argv = build_bwrap_argv(tmp_path, ["echo"], timeout_s=3, mem_mb=64)
    for flag in ("--unshare-all", "--die-with-parent", "--new-session", "--clearenv"):
        assert flag in argv
    assert str(os.path.expanduser("~")) not in argv
    assert argv[argv.index("--cpu=4") if "--cpu=4" in argv else -1] == "--cpu=4"
    assert "--as=67108864" in argv and "--nproc=64" in argv
