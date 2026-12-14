# The trivial transistor

`src/compyct/examples/trivial_xtor.va` is a tiny Verilog-A transistor model.
It is not a realistic model of any device (it doesn't even capture
pinch-off), but its family curves look typical. Most importantly, it is
mathematically simple enough to evaluate exactly in Python. The tests use it
to check the testbenches against the analytical model in
`compyct.examples.trivial_xtor_defs.TrivialXtor`.

## Parameters

| Parameter | Kind | Default | Units | Meaning |
|---|---|---|---|---|
| `l` | instance | 5e-6 | m | Channel length |
| `w` | instance | 1e-6 | m | Channel width (also the norm width) |
| `n` | model | 1.5 | | Subthreshold ideality factor |
| `cg` | model | 1e-3 | F/m² | Gate capacitance per area |
| `u0` | model | 1 | m²/(V·s) | Low-field mobility |
| `vs` | model | 1e5 | m/s | Saturation velocity |
| `vt0` | model | 0.4 | V | Threshold voltage |
| `ttrap` | model | 1e-3 | s | Trap time constant |
| `gtrap` | model | 0.02 | | Trap-induced threshold shift factor |
| `fnscale` | model | 1.0 | A²/(Hz·V) | Flicker noise PSD at 1 Hz, per volt of $V_{GS}$ |
| `cgd0` | model | 0 | F | Constant gate-drain capacitance |
| `rg` | model | 1e-3 | Ω | Gate resistance (thermal noise included) |
| `gamma` | model | 1 | | Channel thermal noise factor |

The thermal voltage is $\phi_t = k_B T / q$.

## Large-signal equations

### Gate resistance

The gate resistance $r_g$ connects the external gate `g` to an internal gate
`g'`, and everything else in the model (charges, current, traps) is attached
to `g'`. With $r_g = 0$ the two nodes are collapsed. No DC current flows into
the gate, so at DC $V_{G'} = V_G$, and $r_g$ only appears in the small-signal
and noise equations. Below, $V_{GS}$ and $V_{DG}$ always mean the internal
$V_{G'S}$ and $V_{DG'}$.

### Traps

An internal node `trap` is driven toward $V_{DG}$ through a 1 Ω resistor and
loaded by a capacitor of $\tau = $ `ttrap` farads, so its voltage $V_{tr}$ obeys

$$\tau \frac{dV_{tr}}{dt} = V_{DG} - V_{tr} .$$

The trap voltage shifts the threshold by

$$\Delta V_T = g_{tr} V_{tr}, \qquad g_{tr} = \text{gtrap}.$$

At DC, $V_{tr} = V_{DG}$, so $\Delta V_T = g_{tr} (V_{DS} - V_{GS})$. Well
above the trap corner $f_{tr} = 1/(2\pi\tau) \approx 160$ Hz, the traps are
frozen at their operating-point value.

### Charge

The gate charge per area follows a common expression for interpolating exponential and linear behavior:

$$q_{g}'' = n c_g \phi_t \ln\!\left(1 + \exp\frac{V_{GS} - V_{T0} - \Delta V_T}{n \phi_t}\right).$$

All of the channel charge $Q_g = w l q_g''$ is assigned to the source
($Q_s = Q_g$), and the only gate-drain charge is the constant overlap
$Q_d = c_{gd0} V_{GD}$:

$$I_{GS} = \frac{dQ_g}{dt}, \qquad I_{GD} = c_{gd0} \frac{dV_{GD}}{dt}.$$

### Velocity and current

The carrier velocity saturates smoothly ($\beta = 2$):

$$v_u = \frac{\mu_0 V_{DS}}{l}, \qquad v = \frac{v_u}{\left(1 + (v_u/v_s)^\beta\right)^{1/\beta}} ,$$

and the drain current is charge times velocity:

$$I_D = w \, q_g'' \, v .$$

Since $q_g''$ depends only on $V_{GS}$ (and the traps) and $v$ only on
$V_{DS}$, the current never pinches off.

### Body

The body is tied to the source by a 1 Ω resistor, and carries no other
current. The analytical model assumes the body is at the source potential, as
in all the testbenches.

### Gate voltage for a given current

Inverting $I_D$ at DC (traps at $V_{DG}$) gives a closed form, used by
`TrivialXtor.VG_for_ID` for the drain-current-driven testbenches. With
$s = I_D / (w n c_g \phi_t v)$ and $u = \ln(e^s - 1)$,

$$V_{GS} = \frac{u n \phi_t + V_{T0} + g_{tr} V_{DS}}{1 + g_{tr}} .$$

## Small-signal equations

### Frozen traps

With the traps frozen, the derivatives at the operating point are

$$C_{gs} = \frac{\partial Q_g}{\partial V_{GS}} = \frac{w l c_g}{1 + \exp\frac{V_{T0} + \Delta V_T - V_{GS}}{n\phi_t}}, \qquad C_{gd} = c_{gd0}, \qquad C_{gg} = C_{gs} + C_{gd},$$

$$g_m = \frac{\partial I_D}{\partial V_{GS}} = \frac{C_{gs}}{l} v, \qquad
g_{ds} = \frac{\partial I_D}{\partial V_{DS}} = w q_g'' \frac{\mu_0}{l} \left(1 + (v_u/v_s)^\beta\right)^{-1/\beta - 1} .$$

With port 1 at (internal) gate-source and port 2 at drain-source, the
intrinsic Y-parameters are

$$
Y = \begin{pmatrix}
j\omega C_{gg} & -j\omega C_{gd} \\
g_m - j\omega C_{gd} & g_{ds} + j\omega C_{gd}
\end{pmatrix}.
$$

### Moving traps

At lower frequencies the trap voltage follows $v_{dg}$ through a first-order
low-pass filter:

$$v_{tr} = H v_{dg}, \qquad H(\omega) = \frac{1}{1 + j\omega\tau} .$$

Since $\partial I_D / \partial \Delta V_T = -g_m$ and
$\partial Q_g / \partial \Delta V_T = -C_{gs}$, the trap adds
$-g_m g_{tr} H (v_d - v_g)$ to the drain current and
$-j\omega C_{gs} g_{tr} H (v_d - v_g)$ to the gate current:

$$
Y = \begin{pmatrix}
j\omega \left(C_{gs}(1 + g_{tr} H) + C_{gd}\right) & -j\omega \left(C_{gd} + C_{gs} g_{tr} H\right) \\
g_m (1 + g_{tr} H) - j\omega C_{gd} & g_{ds} - g_m g_{tr} H + j\omega C_{gd}
\end{pmatrix}.
$$

At DC ($H = 1$) the effective output conductance is $g_{ds} - g_{tr} g_m$,
which can be small or even negative, so the trap strongly affects anything
seen through $y_{22}$.

### Gate resistance

$r_g$ in series with port 1 turns the intrinsic $Y$ (either of the above)
into the extrinsic

$$
Y^{ext} = \frac{1}{D} \begin{pmatrix}
y_{11} & y_{12} \\
y_{21} & y_{22} + r_g \Delta_Y
\end{pmatrix},
\qquad D = 1 + r_g y_{11}, \qquad \Delta_Y = y_{11} y_{22} - y_{12} y_{21} .
$$

(Eliminate the internal gate voltage $v_{g'} = v_g - r_g i_g$ from the
intrinsic equations.) With $r_g = 0$, $Y^{ext} = Y$.

`TrivialXtor.eval_testbench` converts the frozen-trap $Y^{ext}$ to
S-parameters for the S-parameter testbenches. These run at 100 MHz and above,
where the traps are completely frozen.

## Noise

There are three independent noise sources, all one-sided PSDs:

- a flicker current noise from drain to source,
  $$S_{I_D}(f) = \frac{\text{fnscale} \cdot |V_{GS}|}{f} ,$$
  (VACASK uses the absolute value of a noise source's power);
- a channel thermal current noise from drain to source,
  $S_{I_D} = 4 k_B T \gamma g_m$, with $\gamma = $ `gamma` and the frozen-trap
  $g_m$ at the operating point (so it vanishes at $V_{DS} = 0$, unlike a real
  channel's $4 k_B T g_{d0}$). Below, $S_{I_D}$ means the sum of the two drain
  noises;
- the thermal noise of the gate resistance, equivalent to a voltage in series
  with the gate, $S_{V_g} = 4 k_B T r_g$ (at the device temperature).

### Flicker testbench

The flicker testbenches (`compyct.testbenches.noise`) hold the external gate
with an ideal voltage source (port 1) and leave the drain open (port 2). The
drain noise current then only sees $y^{ext}_{22}$. The gate resistance noise
is in series with port 1's source, so, like a gate voltage, it produces
$v_d = -(y^{ext}_{21}/y^{ext}_{22}) v_g$. So:

$$
S_{v,out} = \frac{S_{I_D} + |y^{ext}_{21}|^2 S_{V_g}}{|y^{ext}_{22}|^2}, \qquad
G = \left|\frac{y^{ext}_{21}}{y^{ext}_{22}}\right|^2, \qquad
S_{v,in} = \frac{S_{v,out}}{G} = \frac{S_{I_D}\,|D|^2}{|y_{21}|^2} + 4 k_B T r_g ,
$$

using the moving-trap $Y$ above. Well above the trap corner (and with
$C_{gd} = 0$, $r_g = 0$ and $\gamma = 0$) the gate-referred noise reduces to

$$S_{v,in} = \frac{\text{fnscale} \cdot V_{GS}}{f \, g_m^2} .$$

## The analytical model

`TrivialXtor(patch)` evaluates the equations above for a parameter patch.
`TrivialXtor.eval_testbench(tb)` produces the same `Result` that simulating
`tb` would, for:

| Testbench | Model used |
|---|---|
| `DCIdVg`, `DCIdVd` | $I_D$ with traps at DC |
| `VDriveXtorSParTB`, `IDriveXtorSParTB` | frozen-trap $Y^{ext}$, converted to S |
| `XtorVDriveFlickerTB`, `XtorIDriveFlickerTB` | noise with moving-trap $Y^{ext}$ |

The drain-current-driven testbenches solve for $V_{GS}$ with `VG_for_ID`.
`tests/test_testbenches.py` compares each against simulation to within
simulator tolerances.
