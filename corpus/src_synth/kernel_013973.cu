// task: Float 1D Ambiguity Function computation
// injection_type: war_data_race

#include <cuda_runtime.h>

#define PI 3.14159265358979323846f

__device__ float ambiguity_function(float x, float y) {
    return sin(2 * PI * (x - y));
}

extern "C" __global__ void kernel_entry(
    const float* input1, const float* input2,
    float* output, int length
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= length) return;

    output[idx] = ambiguity_function(input2[idx], input1[idx]); // Swap the order of read and write
}
