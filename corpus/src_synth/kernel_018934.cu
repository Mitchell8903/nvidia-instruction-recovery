// task: Compute IxIt product (half, Ix*It)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(
    char* output,
    const short* input_x,
    const int* input_t,
    int width,
    int height
) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= static_cast<long long>(height) || col >= static_cast<long long>(width)) {
        return;
    }

    float ix = static_cast<float>(input_x[row * width + col]);
    int it = input_t[row * width + col];

    float result = multiply(ix, static_cast<float>(it));

    // Removed __syncthreads()
    output[row * width + col] = static_cast<char>(result);
}
