// task: Gamma correction (float, power function)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float gamma_correction(float pixel_value, float gamma) {
    return powf(pixel_value, 1.0f / gamma);
}

extern "C" __global__ void kernel_entry(float *output, const float *input, float gamma, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(width) * height) { // Change '<' to '<='
        output[idx] = gamma_correction(input[idx], gamma);
    }
}
