// task: Compute the entropy of the fluid per cell (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   fluid_data - pointer to the input data array (float)
// bounds: fluid_data is assumed to be a 1D array with a known size
// launch: grid-stride loop, full range of indices

__device__ float entropy(float value) {
    return -value * logf(value);
}

extern "C" __global__ void kernel_entry(const float* fluid_data, float* entropy_output, int num_cells) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_cells) {
        return;
    }

    float value = fluid_data[idx];  // Original line
    float ent = entropy(value);

    // Injected vulnerability: out-of-bounds read
    float oob_value = fluid_data[idx + 1];  // Shifted index by +1

    // Ensure bounds and memory safety
    if (idx < num_cells) {
        entropy_output[idx] = ent;
    }
}
