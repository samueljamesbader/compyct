# Noise parameters

This page covers how the noise figure testbench gets a two-port's noise
parameters ($NF_{min}$, $R_n$, $G_{opt}$, $B_{opt}$ and Lange's invariant $N$)
from VACASK's noise analysis. VACASK's `noise` analysis only reports the output
noise PSD (`onoise`) and the power gain from one input source to the output
(`gain`), not a noise correlation matrix. So the testbench measures the noise
with several source impedances and solves for the correlations.

## Conventions

Phasors are RMS-convention: $\tilde v$ represents $v(t) = \sqrt{2}\,\mathrm{Re}[\tilde v e^{j\omega t}]$,
so $\langle v(t)^2 \rangle = |\tilde v|^2$. Noise quantities are (one-sided) power
spectral densities: $\langle |\tilde e|^2 \rangle$ means the mean square of $\tilde e$ per
hertz of bandwidth, and likewise for the cross-spectra
$\langle \tilde e \tilde\imath^* \rangle$. In this convention a resistor $R$ at temperature $T$
has thermal noise $4 k_B T R$ [V²/Hz]. The tildes are dropped below.

$T_0 = 290$ K is the standard noise temperature. The noise factor is defined
with the source at $T_0$, whatever the temperature of the device.

## The noisy two-port

Any linear noisy two-port is equivalent to a noiseless copy of itself preceded
by two noise sources: a series voltage $e$ and a shunt current $i$, generally
correlated. This is the chain (or ABCD) noise representation.

```
          Zs           e
     ┌───/\/\/──────(+ -)──────┬────────┬───────────┐
     │                         │        │           │
    (vs)                      (↑) i     │ noiseless │──── output
     │                         │        │  two-port │
     └─────────────────────────┴────────┴───────────┘
     source                  noise sources at the input
```

Looking back from the noiseless two-port's input, the source and the noise
sources together are a Thevenin source with the same impedance $Z_s$ and
open-circuit voltage $v_s + e + Z_s i$. All the noise therefore reaches the
output exactly the way the signal does, and the noise referred to the source
voltage is

$$v_{eq} = e + Z_s\, i ,$$

whatever the load on the output. Its PSD is

$$
S(Z_s) = \langle |e + Z_s i|^2 \rangle
       = S_v + |Z_s|^2 S_i + 2\,\mathrm{Re}\!\left(Z_s C^*\right),
\qquad S_v = \langle |e|^2 \rangle,\; S_i = \langle |i|^2 \rangle,\; C = \langle e\, i^* \rangle .
$$

The noise is fully described by the three correlations $S_v$, $S_i$ (real) and
$C$ (complex): four real numbers at each frequency.

## From correlations to noise parameters

The noise factor is the total noise referred to the source, relative to the
source's own thermal noise at $T_0$. With $Y_s = 1/Z_s = G_s + j B_s$ and
$R_s = \mathrm{Re}\,Z_s = G_s |Z_s|^2$,

$$
F = 1 + \frac{S(Z_s)}{4 k_B T_0 R_s}
  = 1 + \frac{\langle |i + Y_s e|^2 \rangle}{4 k_B T_0 G_s} .
$$

Split $i$ into a part correlated with $e$ and a part $i_u$ that isn't:

$$
i = i_u + Y_c\, e, \qquad Y_c = G_c + j B_c = \frac{\langle i\, e^* \rangle}{\langle |e|^2 \rangle} = \frac{C^*}{S_v} .
$$

Then $\langle |i + Y_s e|^2 \rangle = \langle |i_u|^2 \rangle + |Y_s + Y_c|^2 S_v$.
Writing both terms as thermal-noise equivalents,

$$
R_n = \frac{S_v}{4 k_B T_0}, \qquad
G_u = \frac{\langle |i_u|^2 \rangle}{4 k_B T_0} = \frac{S_i - |Y_c|^2 S_v}{4 k_B T_0},
$$

gives

$$F = 1 + \frac{G_u + R_n |Y_s + Y_c|^2}{G_s} .$$

Minimizing over $Y_s$: the susceptance only appears in $|Y_s + Y_c|^2$, so
$B_{opt} = -B_c$. Setting $\partial F / \partial G_s = 0$ then gives
$G_{opt}^2 = G_u / R_n + G_c^2$. So

$$
G_{opt} = \sqrt{\frac{G_u}{R_n} + G_c^2}, \qquad
B_{opt} = -B_c, \qquad
F_{min} = 1 + 2 R_n (G_c + G_{opt}),
$$

and, equivalently,

$$F = F_{min} + \frac{R_n}{G_s} |Y_s - Y_{opt}|^2 .$$

The testbench reports $NF_{min} = 10 \log_{10} F_{min}$ [dB], $R_n$ [Ω],
$G_{opt}$ and $B_{opt}$ [S], and Lange's invariant

$$N = R_n G_{opt} ,$$

Since
$G_{opt} \ge |G_c|$, $4N / (F_{min} - 1) = 2 G_{opt} / (G_c + G_{opt}) \ge 1$.

A degenerate case: if $e$ and $i$ are fully correlated ($G_u = 0$), as for a
device whose only noise is at its output, then $G_{opt} = |G_c|$, and if the
input admittance is nearly lossless ($G_c \approx 0$), $F_{min} \approx 1$. Computed from
simulation, $G_u$ is then a difference of nearly equal numbers, about
$|Y_c|^2 R_n$ each, so roundoff can dominate both it and $G_c^2$. Since
physically $G_u \ge 0$, this code clips it at 0: roundoff that makes it negative
then leaves $G_{opt} = |G_c|$ exact, but roundoff that makes it positive still
inflates $G_{opt}$, to about $\sqrt{\epsilon}\,|Y_c|$ for a relative error
$\epsilon$ in the correlations. The absolute error in $F_{min}$ is then about
$2 R_n \sqrt{\epsilon}\,|Y_c|$, which is negligible in practice but can be
large relative to $F_{min} - 1$ when that is tiny. 

## Extracting the correlations

Each choice of source impedance gives one real equation in the four unknowns
$S_v$, $S_i$, $\mathrm{Re}\,C$ and $\mathrm{Im}\,C$:

$$S(R + jX) = S_v + (R^2 + X^2)\, S_i + 2R\,\mathrm{Re}\,C + 2X\,\mathrm{Im}\,C .$$

Four source impedances pick them out directly:

| Source | Measures | Gives |
|---|---|---|
| ideal voltage source, $Z_s = 0$ | $S(0) = S_v$ | $S_v$ |
| ideal current source, $Z_s = \infty$ | the noise referred to the source current, $\langle \lvert i + Y_s e \rvert^2 \rangle$ at $Y_s = 0$ | $S_i$ |
| voltage source behind $Z_s=R$ | $S(R)$ | $\mathrm{Re}\,C = \dfrac{S(R) - S_v - R^2 S_i}{2R}$ |
| voltage source behind $Z_s=jX$  | $S(jX)$ | $\mathrm{Im}\,C = \dfrac{S(jX) - S_v - X^2 S_i}{2X}$ |

$R=X=Z_0=50\Omega$ by default. An additional run at $Z_0+jZ_0$ is collected and computed to check the extraction.

The reactance $X$ implemented by a capacitor or inductor or Verilog expressions would naturally have a frequency dependence.  To keep $X = Z_0$ at every frequency and ensure consistent conditioning over the whole range, rather than
only at one point, the testbench sets its inductance separately for each frequency.

Note: in principle $X$ could be negative (i.e. capacitive) but that is not implemented at the moment.

## The testbench circuit

The four source impedances are all in one netlist: a voltage source in series
with a switchable, noiseless impedance (`source_impedance` in
`bench_components.va`), and a current source in parallel at the port. Between
noise analyses the testbench alters the impedance's `mode`, `r` and `l`, and
chooses which source the noise analysis's gain is referred to (`in=`). Every
analysis at a bias point linearizes at the same stored operating point.

```
  port1l       zport1        port1p                                       port2p
    ┌─────[     Zs     ]───┬──────────┐                                 ┌─────────● out+
    │       mode, r, l     │       rf │                                 │ rf
    │                      │     ┌────┴────┐ rfdc   ┌─────┐  rfdc  ┌────┴────┐
(vport1)           iport1 (↑)    │  g_tee  ├────────┤g   d├────────┤  d_tee  │
    │                      │     └────┬────┘        │ DUT │        └────┬────┘
    │                      │       dc │             └──┬──┘          dc │
    │                      │          ● gate bias    s │                ● drain bias
    │                      │                           │
    └──────────────────────┴───────────────────────────┴──────────────────────────● out-
  port1m                                                                          port2m
```

The DUT is biased through the bias tees, as in the S-parameter and flicker
testbenches. Port 2 is left open, and the noise output is the voltage across
it. Its terminals must take their bias through a bias tee, since a bias source
directly on them would short the output. The open load doesn't affect the
result: as shown above, $e$ and $i$ are referred to the input, and the
signal and all the noise share the same path to any load.
The DUT is simulated at the testbench temperature. The source impedance is
noiseless, and the source's thermal noise at $T_0$ enters only through the
definition of $F$ above.
