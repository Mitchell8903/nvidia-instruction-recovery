// task: Generate energy spectrum for cosmic rays (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input data array of float values
// bounds: in_data size is at least 1 element and up to 2^31 elements
// launch: grid stride loop with dynamic parallelism if needed

__device__ float calculate_energy(float value) {
    // Example energy calculation (replace with actual formula)
    return value * value;
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(size)) { // Change from < to <=
        out_data[idx] = calculate_energy(in_data[idx]);
    }
}
