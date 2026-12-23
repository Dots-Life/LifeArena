"""Executor-owned MCP services around the existing native agent lifecycle."""
from __future__ import annotations
from contextlib import asynccontextmanager
from pathlib import Path
import asyncio, json, logging, shlex, time
from harbor.models.task.config import MCPServerConfig
from life_arena.runtime.context import defer_agent_end

async def checked(environment, command, timeout=120):
    result = await environment.exec(command, user="root", timeout_sec=timeout)
    if result.return_code:
        raise RuntimeError("managed MCP setup failed: " + (result.stderr or result.stdout)[-2000:])
    return result.stdout

@asynccontextmanager
async def managed_services(agent, environment):
    profile = agent.cc_behavior.harness
    trial_id = getattr(agent, "trial_id", agent.logs_dir.parent.name)
    services = profile.managed_mcp_services
    if not services:
        yield
        return
    if not profile.no_new_privileges:
        raise ValueError("managed MCP requires no_new_privileges for agent/service separation")
    if environment.default_user in (None, 0, "0", "root"):
        raise ValueError("managed MCP requires task.agent.user to name a non-root user")
    roots = []
    original_servers = list(agent.mcp_servers)
    primary_error = None
    try:
        for service in services:
            if service.name in {s.name for s in agent.mcp_servers}:
                raise ValueError("duplicate managed MCP name: " + service.name)
            root = f"/root/life-mcp-{trial_id}/{service.name}"
            roots.append((service,root))
            await checked(environment, "mkdir -p " + shlex.quote(root) + " && chmod 700 " + shlex.quote(root))
            for i,source in enumerate(service.archives):
                await environment.upload_file(Path(source), f"{root}/archive-{i}.tar.gz")
            await environment.upload_file(Path(service.launcher), f"{root}/launch.py")
            python = "python3"
            setup = ("import pathlib,tarfile; p=pathlib.Path(" + repr(root) + "); "
                "[(tarfile.open(f).extractall(p,filter='data')) for f in sorted(p.glob('archive-*.tar.gz'))]")
            await checked(environment, shlex.quote(python) + " -c " + shlex.quote(setup))
            command = [python, root+"/launch.py", "--logs", root+"/logs", "--transport", "streamable-http", "--port", str(service.port)]
            # Per-sandbox loopback only; no service credentials in command or CC environment.
            await checked(environment, "nohup " + shlex.join(command) + " >" + shlex.quote(root+"/server.log") +
                          " 2>&1 </dev/null & echo $! >" + shlex.quote(root+"/pid"))
            url = f"http://127.0.0.1:{service.port}/mcp"
            health = f"http://127.0.0.1:{service.port}/health"
            probe = ("import urllib.request,json; d=json.load(urllib.request.urlopen("+repr(health)+",timeout=2)); "
                     "assert sorted(d['tools']) == "+repr(sorted(service.expected_tools)))
            deadline=time.monotonic()+120
            while True:
                status = await environment.exec(shlex.quote(python)+" -c "+shlex.quote(probe), user="root",timeout_sec=5)
                if status.return_code == 0:break
                if time.monotonic()>deadline:
                    raise RuntimeError("managed MCP readiness failed: "+service.name)
                await asyncio.sleep(.2)
            # Verify the actual agent UID cannot read its implementation or gain root.
            code = ("import os,pathlib; p=pathlib.Path("+repr(root)+"); "
                    "assert os.getuid()!=0; "
                    "assert not os.access(p,os.R_OK); "
                    "assert 'NoNewPrivs:\t1' in pathlib.Path('/proc/self/status').read_text()")
            result = await agent.exec_as_agent(environment, "setpriv --no-new-privs -- "+shlex.quote(python)+" -c "+shlex.quote(code), timeout_sec=15)
            if result.return_code:raise RuntimeError("managed MCP privilege separation failed")
            agent.mcp_servers.append(MCPServerConfig(name=service.name,transport="streamable-http",url=url))
            (agent.logs_dir/f"managed-mcp-{service.name}.json").write_text(json.dumps(
                {"name":service.name,"url":url,"ready":True,"agent_read_denied":True,"no_new_privileges":True},indent=2))
        yield
    except BaseException as exc:
        primary_error = type(exc).__name__
        raise
    finally:
        agent.mcp_servers = original_servers

        async def collect():
            # Preserve the public downloads; record teardown separately.
            errors = []
            record = {"status": "collecting", "primary_error": primary_error, "errors": errors}
            target = agent.logs_dir / "managed-mcp-archive.json"
            target.write_text(json.dumps(record, indent=2))
            first_error = None
            try:
                for service, root in reversed(roots):
                    operations = (
                        ("stop", lambda: checked(environment,
                            "test ! -f " + shlex.quote(root + "/pid") +
                            " || kill $(cat " + shlex.quote(root + "/pid") + ")", timeout=15)),
                        ("logs", lambda: collect_logs(environment, root, agent.logs_dir, service.name)),
                    )
                    for phase, operation in operations:
                        try:
                            await operation()
                        except Exception as exc:
                            first_error = first_error or exc
                            errors.append({"service": service.name, "phase": phase,
                                           "exception_type": type(exc).__name__, "message": str(exc)})
                record["status"] = "failed" if errors else "complete"
            except BaseException:
                record["status"] = "interrupted"
                raise
            finally:
                target.write_text(json.dumps(record, indent=2))
            if first_error is not None and primary_error is None:
                raise first_error

        async def finish():
            try:
                await collect()
            except Exception:
                if primary_error is None:
                    raise
                # Also preserve the execution error if writing the local
                # archive status itself fails (e.g. a full host filesystem).
                logging.getLogger(__name__).exception(
                    "Managed MCP teardown failed after %s", primary_error)

        if roots and not defer_agent_end(finish):
            # Compatibility for direct harness callers without standard runtime.
            await finish()


async def collect_logs(environment, root, logs_dir, name):
    exists = await environment.exec("test -d " + shlex.quote(root + "/logs"),
                                    user="root", timeout_sec=10)
    if exists.return_code == 0:
        await environment.download_dir(root + "/logs", logs_dir / (name + "-tools"))
    exists = await environment.exec("test -f " + shlex.quote(root + "/server.log"),
                                    user="root", timeout_sec=10)
    if exists.return_code == 0:
        await environment.download_file(root + "/server.log", logs_dir / f"managed-mcp-{name}.log")
