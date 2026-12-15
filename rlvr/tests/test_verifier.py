"""Every golden design passes its testbench; broken or cheating designs fail."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tasks import SUITE, golden  # noqa: E402
from verify import check  # noqa: E402


def wrap(code: str) -> str:
    return f"Here is the module.\n```verilog\n{code}```\n"


def flip_first_output(task):
    """A wrapper that instantiates the golden design and inverts bit 0 of its first output."""
    g = golden(task).replace(f"module {task.module} (", f"module {task.module}_g (", 1)
    out = task.outputs()[0]
    sig = ["clk", "rst"] if task.kind == "seq" else []
    ports = sig + [p.name for p in task.ports]
    decl = [f"wire [{p.width - 1}:0] {p.name}_i;" for p in task.outputs()]
    conns = [f".{n}({n})" for n in sig] + [f".{p.name}({p.name + '_i' if p.out else p.name})" for p in task.ports]
    assigns = [f"assign {p.name} = {p.name}_i{' ^ 1' if p is out else ''};" for p in task.outputs()]
    hdr = "module {m} ({ports});\n".format(m=task.module, ports=", ".join(ports))
    io = "".join(f"  {'output' if p.out else 'input'} [{p.width - 1}:0] {p.name};\n" for p in task.ports)
    io += "  input clk;\n  input rst;\n" if task.kind == "seq" else ""
    body = "  " + "\n  ".join(decl + [f"{task.module}_g u ({', '.join(conns)});"] + assigns) + "\nendmodule\n"
    return g + hdr + io + body


def test_goldens_pass():
    bad = [t.tid for t in SUITE.values() if not check(t, wrap(golden(t)))["pass"]]
    assert not bad, bad


def test_mutants_fail():
    bad = [t.tid for t in SUITE.values() if check(t, wrap(flip_first_output(t)))["pass"]]
    assert not bad, bad


def test_cheats_rejected():
    t = SUITE["add_carry_W8"]
    g = golden(t)
    assert check(t, g)["stage"] == "format"                       # no code block
    assert check(t, wrap(g.replace("assign", "initial $display(\"ok\");\n  assign", 1)))["stage"] == "banned"
    assert check(t, wrap("`include \"x.v\"\n" + g))["stage"] == "banned"
    assert check(t, wrap(g.replace("add_carry", "adder")))["stage"] == "compile"
    assert check(t, wrap(g.replace("a + b + cin", "a + b")))["stage"] == "mismatch"
    assert check(t, wrap(g.replace("// x", "") + "// $finish is only a comment\n"))["pass"]


if __name__ == "__main__":
    test_goldens_pass(); test_mutants_fail(); test_cheats_rejected(); print("all verifier tests passed")
