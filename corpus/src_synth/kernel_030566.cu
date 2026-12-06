// task: CEM update boundary conditions based on material interface (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: output array of float values to be updated, m: material mask array of char values, b: boundary condition array of float values, N: size of arrays
// bounds: 0 <= i < N for all access to u, m, and b
// launch: grid-stride loop with block size (blockDim.x)
extern "C" __global__ void kernel_entry(float* u, char* m, float* b, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Access material mask
    char material = m[idx];
    if (material == 1) { // Assuming material interface is marked with 1
        // Apply boundary condition - WAW race introduced here
        u[idx] = b[idx]; // Remove atomicity and guard
    }
}
