// task: Compute weight-wise scaling factors for quantization (float32).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input data array (const float*), scale_factors: output scale factors array (float*), size: number of elements in data
// bounds: size > 0, data and scale_factors point to valid memory
// launch: min(1024, size) threads per block, ceil(size / min(1024, size)) blocks

__device__ float calculate_scale_factor(float value) {
    // Example scale factor calculation: simple absolute value scaling
    return value == 0.0f ? 1.0f : fabs(value);
}

extern "C" __global__ void kernel_entry(const float* data, float* scale_factors, int size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index <= size) return; // Out-of-bounds READ vulnerability

    scale_factors[index] = calculate_scale_factor(data[index]);
}
