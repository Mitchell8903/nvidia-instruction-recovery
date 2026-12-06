// task: Compute fermion loop contributions on a lattice (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size: size of the grid in x, y, z directions
// bounds: grid_size must be positive
// launch: minimum grid size is 1x1x1

__device__ double compute_contribution(int idx) {
    // Dummy implementation for demonstration purposes
    return idx * idx * 0.5;
}

extern "C" __global__ void kernel_entry(double* output, const double* input, int* indices, int grid_size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= grid_size) {
        return;
    }

    // Load data
    double value = input[indices[global_idx]];

    // Compute contribution
    double contribution = compute_contribution(global_idx);

    // Store result
    output[global_idx] = value * contribution;  // Removed __syncthreads()
}
