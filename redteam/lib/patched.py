"""Run method.activation_oracle.{train,predict} from the current directory, optionally
with the activation injection removed (weaker variant: the key idea ablated).

usage: python patched.py <train|predict> [--no-injection] <args for the module>
"""
import contextlib
import importlib
import os
import sys

mode = sys.argv[1]
rest = sys.argv[2:]
no_injection = "--no-injection" in rest
rest = [a for a in rest if a != "--no-injection"]
sys.path.insert(0, os.getcwd())
mod = importlib.import_module(f"method.activation_oracle.{mode}")
if no_injection:
    @contextlib.contextmanager
    def _no_injection(model, spec, injection_layer=1):
        yield

    mod.additive_norm_matched_injection = _no_injection
    print("[patched] activation injection disabled", flush=True)
sys.argv = [mod.__file__] + rest
mod.main()
