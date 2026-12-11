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

## Current-driven voltage biaser: `idrive_vbiaser`

Ports `(vp, vn, cp, cn)`, instance parameters `idrive`, `vmin`, `vmax`, `mode`.
`idrive_vbiaser` is a servo: it sets the voltage `V(vp,vn)` so that the
current through the `cp`→`cn` branch is `idrive`. For example, to bias a
transistor at a given drain current, put `cp`/`cn` in series with the drain and
`vp`/`vn` across gate–source.

```
  vp o──────┐
          ┌─┴─┐
          │ + │  V = vmid + vhalf·tanh(V(vb)/vhalf)
          │ - │      (vb solved so that V(is) = idrive)
          └─┬─┘
  vn o──────┘

  cp o──────( 0 V, current V(is) → )──────o cn
```

- **`cp`–`cn`** is a 0 V sense branch (an ammeter). Its current is the
  internal unknown `V(is)` (in A, numerically). Positive current flows into
  `cp` from the external circuit, through the module, and out of `cn`.
- **`vp`–`vn`** is a voltage source whose value is set by the internal unknown
  `vb`, and its current is whatever the circuit needs.
- **The servo:** `vb`'s KCL row enforces `V(is) = idrive`.

**Bounds.** The source voltage is bounded smoothly to (`vmin`, `vmax`):
`V(vp,vn) = vmid + vhalf·tanh(V(vb)/vhalf)`, where `vb` is an unbounded internal
unknown. A Newton iteration can overshoot in `vb`, but the device only ever sees
a voltage inside the range, so models with exponentials don't overflow. A hard
clamp would instead give a zero derivative outside the range and a singular
Jacobian. `vmin` and `vmax` default to 0, and the model stops with a fatal error
unless `vmax > vmin`, so the bench must set them.

Choose bounds that contain the answer with some margin: if `idrive` is
unreachable within (`vmin`, `vmax`), there is no solution, `vb` runs off, and
the operating point fails. Bounds that are much wider than needed give up the
protection. Read the bias as `V(vp,vn)`, not `V(vb)`.

**Modes.** With `mode=1` ("hold"), `vb`'s row becomes `V(vb) = 0`: `V(vp,vn)`
is held at `vmid` and the sense branch is a plain short. The testbench uses
this twice:

- **Starting the servo.** Newton's method starts from all unknowns at 0, and
  the servo's only handle on `vb` is the device's transconductance
  `d(current)/d(V(vp,vn))`. A transistor at `VDS = 0` has none, so the
  Jacobian is singular on the first iteration. Instead, solve and store the
  operating point with `mode=1` (the device biased at `vmid`), then switch to
  `mode=0` and solve again from the stored solution (VACASK:
  `nodeset="<stored>"`). Later bias points warm-start from the previous one and
  don't need this.
- **Small-signal analyses.** There the servo equations would force the
  small-signal `cp`→`cn` current to 0, leaving `vb` undetermined. Instead, as
  with `bias_tee3`, solve and store the operating point with `mode=0`, then
  switch to `mode=1` and linearize at the stored solution without re-solving it
  (VACASK: `nodeset="<stored>" opsolve=0`), so the bias source holds its
  operating-point value.

**Formulation.** The sense branch and the servo use only current contributions,
so no nodes are collapsed and both modes have the same unknowns (which is what
lets a solution stored in one mode be reused in the other): the internal node
`is`'s KCL row enforces `V(cp,cn) = 0`. The bias source is a voltage
contribution, `V(vp,vn) <+ …`, whose value is never identically 0, so OpenVAF
gives it its own current unknown rather than collapsing nodes.
