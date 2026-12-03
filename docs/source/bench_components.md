# Testbench components

`src/compyct/testbenches/bench_components.va` contains Verilog-A models of
idealized components used in testbenches.

## Ideal bias tees

Both bias tees have ports `(dc, rf, rfdc)`. Ideally, `rfdc` sees `dc` at DC and
`rf` at any nonzero frequency. Both models switch their equations on
`analysis("static")`, which is 1 during DC / operating-point analyses.

| | `bias_tee1` | `bias_tee2` |
|---|---|---|
| DC / operating point | ideal | ideal |
| AC, S-parameters, noise | ideal | ideal (except at exactly f = 0, where it is singular) |
| Transient, harmonic balance | **wrong**: bias is lost | holds the operating-point bias (infinite L and C) |
| Internal nodes | none | 2 |

Use `bias_tee1` for DC / small-signal benches, and `bias_tee2` when the
bench also runs transient or other large-signal non-static analyses.

Both models assume the simulator re-evaluates the model with the non-static
flag when building the small-signal matrix, rather than reusing the
operating-point Jacobian.

### `bias_tee1`: simple, not transient-safe

In static analyses the DC feed (`dc`–`rfdc`) is a short and the DC block
(`rf`–`rfdc`) is an open. In non-static analyses they swap: the DC feed is an
open and the DC block is a short.

For small-signal analysis only the derivatives at the operating point matter,
so this behaves as an ideal bias tee there. In transient, however, the
non-static equations are applied to the full signal. At t = 0, `rfdc` snaps
from `V(dc)` to `V(rf)` and the DC feed current drops to zero, so the bias
is lost. That jump can also cause convergence failure at the first step.

### `bias_tee2`: transient-safe

`bias_tee2` "samples" the operating point onto two internal nodes during
static analyses, and "holds" it there during non-static analyses, like an
analog sample-and-hold.

**Static (DC / operating point)**

```
  rf o─────────  ╳  ─────────┐            (rffeed: open, I = 0)
                             │
                             ●──────────o rfdc
                             │
  dc o───────────────────────┘            (dcfeed: short, V = 0)


  "Sample" the operating point onto the hold nodes:

    rffeed_vhold                  dcfeed_ihold
          │                              │
        ┌─┴─┐                          ┌─┴─┐
        │ + │  V = V(rf,rfdc)          │ + │  V = I(dc→rfdc)
        │ - │                          │ - │  (numerically, in A)
        └─┬─┘                          └─┬─┘
         ─┴─ gnd                        ─┴─ gnd
```

**Non-static (AC, transient, noise, …)**

```
              ┌──────────────────────┐
  rf o────────┤+        VCVS        -├──────┐
              │ V = V(rffeed_vhold)  │      │
              └──────────────────────┘      │
                                            ●──────────o rfdc
              ┌──────────────────────┐      │
  dc o────────┤        VCCS        → ├──────┘
              │ I = V(dcfeed_ihold)  │
              └──────────────────────┘


  "Hold" the operating point. Nothing else connects to these nodes:

    rffeed_vhold                  dcfeed_ihold
          │                              │
         ═╪═ 1 F                        ═╪═ 1 F
          │                              │
         ─┴─ gnd                        ─┴─ gnd
```

The VCVS and VCCS read the hold-node voltages but take no current from them,
so in non-static analyses the hold nodes are connected only to their own 1 F
capacitors. No current ever reaches them, which has two consequences:

- **Transient:** the hold nodes keep their operating-point values. The DC
  block keeps a fixed voltage whatever current flows through it, and the DC
  feed carries a fixed current whatever voltage is across it. From the ports
  this is an infinite capacitor (dV/dt = I/C = 0) and an infinite inductor
  (dI/dt = V/L = 0).
- **AC:** the small-signal value of each hold node is 0 for any f > 0. The
  VCVS becomes a short and the VCCS becomes an open, giving ideal bias-tee
  behavior.

The 1 F value is irrelevant: any nonzero value gives the same port behavior.
It only makes the hold nodes keep their value over time.

**Caveats**

- An AC analysis at exactly f = 0 is singular: the hold capacitors have zero
  admittance, so nothing determines the hold-node voltages.
- A transient run that skips the initial operating point starts the hold
  nodes at 0, i.e. with no bias.
