// task: Simulate quantum tunneling through a potential barrier (double, finite difference time domain for Schrödinger)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* psi: wavefunction data, float dx: spatial step, float dt: time step, int nx: number of grid points
// bounds: nx > 2
// launch: 1 block per grid, blockDim.x == nx-2

extern "C" __global__ void kernel_entry(double* psi, float dx, float dt) {
    long long idx = blockIdx.x + 1;
    if (idx < 0 || idx >= gridDim.x - 1) return;

    __shared__ double s_psi[3];
    s_psi[0] = psi[idx - 1]; // Out-of-bounds read here: accessing psi[-1]
    s_psi[1] = psi[idx];
    s_psi[2] = psi[idx + 1];

    __syncthreads();

    float V = 0.5 * (s_psi[2] - 2 * s_psi[1] + s_psi[0]) / dx / dx;
    float k = sqrt(2 * (-V) / dt);
    psi[idx] += dt * (s_psi[2] - 2 * s_psi[1] + s_psi[0]) / dx / dx / 2;

    __syncthreads();
}
