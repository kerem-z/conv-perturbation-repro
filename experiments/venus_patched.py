import builtins
import importlib.util
import itertools
import os
import random
import sys

import gurobipy

VENUS_DIR = os.path.expanduser(os.environ.get("VENUS_DIR", "~/venus2"))
sys.path.insert(0, VENUS_DIR)

builtins.gurobipy = gurobipy
builtins.itertools = itertools
builtins.random = random


class _ListValues(gurobipy.tupledict):
    def values(self):
        return list(super().values())


class _Model(gurobipy.Model):
    def addVars(self, *args, **kwargs):
        return _ListValues(super().addVars(*args, **kwargs))


gurobipy.Model = _Model

import venus.split.node_splitter as node_splitter

node_splitter.l = node_splitter.n = "?"

if __name__ == "__main__":
    os.chdir(VENUS_DIR)
    spec = importlib.util.spec_from_file_location("venus_cli", os.path.join(VENUS_DIR, "__main__.py"))
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    cli.main()
