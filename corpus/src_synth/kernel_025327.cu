// task: Calculate Cosine similarity (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *a, float *b, float *output, int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    #pragma unroll
    for (int i = 0; i < n; ++i) {
        dot_product += a[index * n + i] * b[i];
        norm_a += a[index * n + i] * a[index * n + i];
        norm_b += b[i] * b[i];
    }

    if (norm_a > 0.0f && norm_b > 0.0f) {
        output[index] = dot_product / (sqrtf(norm_a) * sqrtf(norm_b));
    } else {
        output[index] = 1.0f; // or some other default value
    }
}
