// task: Apply boundary constraints to float salp positions
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - pointer to float array of salp positions
// bounds: positions array is allocated with sufficient size to hold all salp positions
// launch: number of blocks and threads per block determined by the problem size

__device__ float constrain(float pos, float lower_bound, float upper_bound) {
    if (pos < lower_bound) return lower_bound;
    if (pos > upper_bound) return upper_bound;
    return pos;
}

extern "C" __global__ void kernel_entry(float* positions, long long num_positions, float lower_bound, float upper_bound) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds guard
    // if (idx >= num_positions) return;

    positions[idx] = constrain(positions[idx], lower_bound, upper_bound);
}
