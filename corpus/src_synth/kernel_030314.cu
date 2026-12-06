// task: FEM apply Dirichlet boundary conditions (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x[]: input array of floats
// bounds: x is at least of size n, index 0 must be initialized to the value of the boundary condition
// launch: grid-stride loop, block size can be any positive integer
extern "C" __global__ void kernel_entry(float* x, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Apply Dirichlet boundary condition at index 0
    if (idx == 0) {
        x[0] = 42.0f; // Example boundary condition value
    }

    __syncthreads(); // Remove this barrier to introduce a RAW race
}
