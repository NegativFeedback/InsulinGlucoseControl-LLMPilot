"""examples/python/igc_example.py — minimal Python caller.

Python does NOT need the compiled C library. juliacall loads the package
in-process and maps Python types onto Julia ones, so the native API is
reachable directly and with far less marshalling than the C route.

    pip install juliacall
    python examples/python/igc_example.py

The first run installs Julia dependencies and takes a few minutes.
"""
import os
from juliacall import Main as jl

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

jl.seval("using Pkg")
jl.Pkg.activate(REPO)
jl.seval("using InsulinGlucoseControl")

model = jl.baked_hovorka(jl.seval("(BW = 70.0,)"))

# BUILD THE STATE BY NAME. The storage order is chosen by the symbolic
# simplifier and is NOT the order the equations are published in — for
# Hovorka it is [x3 x2 x1 s2 s1 Q2 Q1 I_t G2 G1]. Indexing positionally
# puts glucose mass into an insulin-action state and the run returns NaN.
names = [str(s) for s in jl.state_names(model)]
initial = {"Q1": 100.0, "Q2": 100.0, "I_t": 5.0}
x = [initial.get(n, 0.0) for n in names]
print("states:", names)

g = jl.observable_value(model, jl.Symbol("G_t"), x)
print(f"initial glucose: {g:.4f} mmol/L")

# Six hours of open-loop basal at 10 mU/min.
for k in range(72):
    x = list(jl.advance(model, x, [10.0], [0.0], k * 5.0, 5.0))
print(f"glucose after 6 h: {jl.observable_value(model, jl.Symbol('G_t'), x):.4f} mmol/L")

# The full simulation stack is reachable the same way.
print("\nAvailable metrics:", len(jl.available_metrics(model)))
