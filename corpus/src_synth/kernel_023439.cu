// task: Romberg Integration (first Richardson step) for float x times sine x (x*sin(x)) with global atomic sum with error estimation (Runge's rule)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Calculate x*sin(x)
    float x_sin_x = input[idx] * sinf(input[idx]);

    // Perform Romberg integration step
    float h = 1.0f / N;  // Step size
    float r = x_sin_x * h * h;

    // Non-atomic write instead of atomicAdd
    output[0] += r;
}
