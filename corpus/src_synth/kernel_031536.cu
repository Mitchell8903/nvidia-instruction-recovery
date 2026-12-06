// task: DC Load Flow B_prime matrix construction (from reactances, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   reactances: input float array of reactance values
// bounds: grid.x * blockDim.x <= size of reactances
// launch: one block per row of B_prime matrix

__device__ float get_distance(long long i, long long j) {
    return (i != j) ? 1.0f : 0.5f;
}

extern "C" __global__ void kernel_entry(float* B_prime, const float* reactances, int size) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= size) {
        return;
    }

    for (int col = 0; col <= size; ++col) { // Out-of-bounds write: col should be < size
        B_prime[row * size + col] = get_distance(row, col);
    }
}
