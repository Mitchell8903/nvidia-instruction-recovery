// task: Update pressure using explicit Euler step (double, P_new = P_old + dt * dPdt)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double* pressures: input/output array of pressures at grid points
//         double* dpdt:      input array of partial derivatives of pressure with respect to time
//         double dt:          time step for the update
// bounds: pressures and dpdt arrays have size N
// launch: threadsPerBlock = 256, blocksPerGrid = (N + 255) / 256
extern "C" __global__ void kernel_entry(double* pressures, double* dpdt, double dt, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Out-of-bounds write introduced here
        pressures[idx] += dt * dpdt[idx];
    }
}
