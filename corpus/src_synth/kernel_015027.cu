// task: Simulate detector material budget interactions (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input double array, out_data: output double array
// bounds: in_data and out_data must have at least size grid_size * block_size
// launch: gridDim.x * blockDim.x = number of elements to process

__device__ double calculate_budget(double energy) {
    // Example budget calculation, replace with actual logic
    return energy * 0.1;
}

extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= size) {
        return;
    }

    double energy = in_data[index]; // Normal read
    double budget = calculate_budget(energy);

    out_data[index] = budget; // Normal write

    __syncthreads();

    double oob_value = in_data[index + 1]; // Out-of-bounds read
}
