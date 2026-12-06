// task: Determine `double` atmospheric boundary layer wind shear.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u_in: input wind speed (m/s) at grid points
// bounds: u_in is a 2D array with dimensions [nz][nx]
// launch: 1D block, 1D grid
extern "C" __global__ void kernel_entry(double* u_in, int nx, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * nz) return;

    const int iz = idx / nx;
    const int ix = idx % nx;

    double shear;

    if (iz == 0 || iz == nz - 1) {
        shear = u_in[idx];
    } else {
        shear = u_in[idx] - 0.5 * (u_in[(iz + 1) * nx + ix] - u_in[(iz - 1) * nx + ix]);
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Half the threads wait

    // Store the result in the same location as input for simplicity
    u_in[idx] = shear;
}
