// task: FDM explicit scheme for a 1D grid, implementing a custom central difference approximation (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: input array of float values, du: output array of float values
// bounds: u[0..N-1] where N is the grid size
// launch: 1D block and grid sizes must match the grid size (N)
extern "C" __global__ void kernel_entry(float *u, float *du, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > 0 && idx < N - 1) {
        du[idx] = u[idx + 1] - 2.0f * u[idx] + u[idx - 1]; // Removed __syncthreads()
    } else {
        du[idx] = 0.0f; // Boundary conditions
    }
}
