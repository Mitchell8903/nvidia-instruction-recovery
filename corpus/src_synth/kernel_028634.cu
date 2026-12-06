// task: Compute float gate using two linear transformations and element-wise product
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float linear_transform(float x, float a, float b) {
    return a * x + b;
}

extern "C" __global__ void kernel_entry(
    const float* input,
    const float* weights1,
    const float* bias1,
    const float* weights2,
    const float* bias2,
    float* output,
    int input_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < input_size) {
        float transformed1 = linear_transform(input[idx], weights1[0], bias1[0]);
        output[idx] = transformed1; // WAR race: write before read due to missing barrier
        __syncthreads();
        float transformed2 = linear_transform(input[idx], weights2[0], bias2[0]);
        output[idx] *= transformed2;
    }
}
