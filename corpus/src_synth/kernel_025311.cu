// task: General: Perform element-wise floor function for a float array
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, size_t len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    // Vulnerable line: removed the atomicAdd and replaced with a plain write
    output[idx] = floor(input[idx]); // WAW data race here
}
