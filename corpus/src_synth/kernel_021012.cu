// task: Compute dot product for value function evaluation (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float dotProduct(const float* vec1, const float* vec2, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += vec1[i] * vec2[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* vec1, const float* vec2, float* result, int size) {
    *result = dotProduct(vec1, vec2, size);
}
