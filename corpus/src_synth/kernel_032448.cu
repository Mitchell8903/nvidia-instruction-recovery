// task: Variant quality score recalculation (float, FMA)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: Pointer to the input data array (float)
// bounds: input_data points to a valid array of size at least gridDim.x * blockDim.x
// launch: At least one block; varying grid and block sizes are supported

__device__ float fma_variant(float x, float y, float z) {
    return __fmaf_rn(x, y, z);
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x) * blockDim.x) return;

    // Perform some operation using FMA
    float result = fma_variant(input_data[idx], 2.0f, -1.0f);
    output_data[idx] = result;
}
