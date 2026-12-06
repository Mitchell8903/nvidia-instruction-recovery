// task: Perform Instance Normalization inference (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float normalize(float value, float mean, float inv_stddev) {
    return (value - mean) * inv_stddev;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* running_mean,
    const float* running_var,
    float* output,
    int N,
    int C
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N * C) {  // Out-of-bounds read by allowing idx to be equal to N*C
        int c = idx / N;
        float mean = running_mean[c];
        float var = running_var[c];
        float inv_stddev = rsqrtf(var);
        output[idx] = normalize(input[idx], mean, inv_stddev);  // Out-of-bounds read here
    }
}
