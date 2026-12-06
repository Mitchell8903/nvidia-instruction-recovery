// task: Compute IxIt product (float, Ix*It)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = static_cast<long long>(y) * width + x;
        output[index] = input1[index] * input2[index];
    }
}
