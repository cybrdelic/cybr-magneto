# Model and validation

## Discretization

The computational domain is 64 × 24 × 64 mm along x, y, z. It contains 192 × 72 × 192 cells, each 1/3 mm wide. The resting surface is y = 0. A 4 mm liquid layer starts with a seeded, smoothed perturbation of 0.016 mm standard deviation. Every output sample advances nine steps of 1/810 second. The first sample follows the first nine steps.

[Driver definitions](../magneto/drives.py) supply the lower magnet geometry on every substep. Both experiments park the upper probe 80 mm above the bath with its field off. Each magnet has a fixed uniform axial remanence of 1.30 T.

- Carrier has two parallel, same-polarity discs 3 mm thick. Their common upper pole depth moves from 33 to 14.3, 15.65, 14.15 and finally 34.15 mm. The rotation period is 2.37 s.
- Precession has one 5 mm thick disc with a 2.15 s turn period. Depth refers to the pivot depth less half the thickness. The magnet tilts about its center. Simply turning an axially symmetric magnet about its own axis would leave the field unchanged.

## Magnetic response

The [finite magnet kernel](../cuda/lower_magnet.cuh) integrates the equivalent rim current analytically in height and by symmetric midpoint quadrature in angle. It transforms each sample into the magnet frame. For Carrier it sums the two applied field vectors before the magnetization iteration. The upright single-disc axial field sets a scalar pressure reference only.

The equilibrium magnetization magnitude follows the Langevin function with argument \(a = 3\chi H / M_s\).

\[
M(H)=M_s\left(\coth a-\frac{1}{a}\right)
\]

Here \(M_s=28.7\) kA/m and \(\chi=1.2023\). A small-argument expansion avoids cancellation. A spectral projection evaluates the demagnetizing field from the current liquid configuration. This is a quasistatic model with no hysteresis. The applied magnets have no mutual demagnetization, magnetic backing or response to motor torque.

## Liquid transport

The [volume solver](../cuda/volume.cu) uses a Fourier pressure projection, gravity, viscous forces, surface tension and magnetic forcing. Density is 1236 kg/m³. The experiments assume 17.5 mN/m surface tension to study relatively fine peaks. This combination is an uncalibrated material preset.

The [transport step](../cuda/transport.cuh) advects liquid fraction through shared face fluxes with a monotone tanh reconstruction and alternating sweep order. A smoothed level set relaxes toward the fraction. The saved distance is quantized and clipped outside a narrow range. A surface extracted from it may lose thin features even when the fraction is well conserved.

The Fourier solve has periodic boundaries. The far wall, floor and wetting model are approximate. The gas shares the velocity extension, viscosity and density. Droplet separation and contact-line motion have not been validated. The viewing plate is a render mask, with an explicit clearance check in both complete runs.

## How to read the tests

The field test computes a second solution by integrating charged pole faces with 32 radial nodes and 128 azimuths. It checks the CUDA field at 1,536 pose-position combinations. The maximum vector difference must be below 0.001 kA/m. This tests an ideal applied source, independently of the liquid solver.

Complete recordings are checked for finite diagnostics and sample order, fraction-equivalent depth drift below 0.00004 mm, surface clearance and release below 0.5 mm. For Carrier, the two opposing lobes nearly cancel in the centroid. The verifier uses half the unwrapped angle of the second moment of the elevated area inside a radius of 25 mm. Weights are squared height above 1 mm. For Precession it uses the first moment inside 23 mm.

In the reference Carrier recording the axis swept 325.6° between samples 75 and 268. The median count was 12 local maxima above 1 mm using an 11 × 11 cell neighborhood. These are diagnostic measurements of one numerical run. Floating-point order and GPU architecture can change individual peaks.
