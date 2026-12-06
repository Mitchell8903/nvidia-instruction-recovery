// task: Tone mapping using Drago operator (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dragoOperator(float L, float A = 0.6) {
    return pow(L / (L + A), 1.5);
}

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int width,
    int height
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long i = static_cast<long long>(idy) * width + idx;

    if (idx < width && idy < height) {
        float L = input[i];
        output[i + 1] = dragoOperator(L); // Out-of-bounds write
    }
}
