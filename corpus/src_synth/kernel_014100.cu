// task: Float 1D Autocorrelation with masked input (ignore NaNs)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float mask_nan(float value) {
    return isnan(value) ? 0.0f : value;
}

extern "C" __global__ void kernel_entry(const float* input, const char* mask, int len, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(len)) return;

    float sum = 0.0f;
    for (long long j = 0; j <= idx; ++j) { // Changed '<=' to '='
        sum += mask_nan(input[j]) * mask_nan(input[idx - j]);
    }
    output[idx] = sum / (idx + 1);
}
