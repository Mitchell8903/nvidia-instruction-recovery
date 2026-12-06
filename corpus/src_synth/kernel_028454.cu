// task: Batched bfloat16 L2 distance squared for multiple pairs
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <cmath>

#define BFLOAT16_TO_FP32(bf) (reinterpret_cast<const float*>(&bf))[0]

__device__ __forceinline__ float bfloat16_l2_distance_squared(const char* a, const char* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float fa = BFLOAT16_TO_FP32(*reinterpret_cast<const unsigned short*>(a + i * sizeof(unsigned short)));
        float fb = BFLOAT16_TO_FP32(*reinterpret_cast<const unsigned short*>(b + i * sizeof(unsigned short)));
        sum += (fa - fb) * (fa - fb);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const char* a, const char* b, float* output, int n, int batch_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < batch_size) {
        float dist_squared = bfloat16_l2_distance_squared(a + index * n * sizeof(unsigned short), b + index * n * sizeof(unsigned short), n);
        output[index] = dist_squared; // Remove the if (threadIdx.x == 0) guard
    }
}
