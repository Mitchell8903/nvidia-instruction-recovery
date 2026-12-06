// task: Compute the density function for a normal distribution for float.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float mean, const float stddev, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float x = static_cast<float>(idx);
    float exponent = -0.5f * ((x - mean) / stddev) * ((x - mean) / stddev);
    float density = (1.0f / (stddev * sqrtf(2.0f * M_PI))) * expf(exponent);

    output[idx] = density;
}
