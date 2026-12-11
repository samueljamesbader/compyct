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

The thermal voltage is $\phi_t = k_B T / q$.

## Large-signal equations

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

With port 1 at gate-source and port 2 at drain-source, the Y-parameters are

$$
Y = \begin{pmatrix}
j\omega C_{gg} & -j\omega C_{gd} \\
g_m - j\omega C_{gd} & g_{ds} + j\omega C_{gd}
\end{pmatrix},
$$

which `TrivialXtor.eval_testbench` converts to S-parameters for the
S-parameter testbenches. These run at 100 MHz and above, where the traps are
completely frozen.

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

## Noise

The only noise source is a flicker current noise from drain to source, with
one-sided PSD

$$S_{I_D}(f) = \frac{\text{fnscale} \cdot |V_{GS}|}{f} .$$

(VACASK uses the absolute value of a noise source's power.)

### Flicker testbench

The flicker testbenches (`compyct.testbenches.noise`) hold the gate with an
ideal voltage source (port 1) and leave the drain open (port 2). The drain
noise current then only sees $y_{22}$, and a gate voltage produces
$v_d = -(y_{21}/y_{22}) v_g$. So:

$$
S_{v,out} = \frac{S_{I_D}}{|y_{22}|^2}, \qquad
G = \left|\frac{y_{21}}{y_{22}}\right|^2, \qquad
S_{v,in} = \frac{S_{v,out}}{G} = \frac{S_{I_D}}{|y_{21}|^2},
$$

using the moving-trap $y_{21}$ and $y_{22}$ above. Well above the trap corner
(and with $C_{gd} = 0$) the gate-referred noise reduces to 

$$S_{v,in} = \frac{\text{fnscale} \cdot V_{GS}}{f \, g_m^2} .$$

## The analytical model

`TrivialXtor(patch)` evaluates the equations above for a parameter patch.
`TrivialXtor.eval_testbench(tb)` produces the same `Result` that simulating
`tb` would, for:

| Testbench | Model used |
|---|---|
| `DCIdVg`, `DCIdVd` | $I_D$ with traps at DC |
| `VDriveXtorSParTB`, `IDriveXtorSParTB` | frozen-trap Y-parameters, converted to S |
| `XtorVDriveFlickerTB`, `XtorIDriveFlickerTB` | noise with moving-trap $y_{21}$, $y_{22}$ |

The drain-current-driven testbenches solve for $V_{GS}$ with `VG_for_ID`.
`tests/test_testbenches.py` compares each against simulation to within
simulator tolerances.
