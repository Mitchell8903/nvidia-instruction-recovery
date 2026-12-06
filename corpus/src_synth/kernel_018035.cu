// task: Compute Laplacian 3x3 filter (half, shared memory tiled)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height) {

    __shared__ float s_data[5 * 5];

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        s_data[threadIdx.y * 5 + threadIdx.x] = input[idx];

        // Removed __syncthreads()

        float laplacian = 0.0f;
        if (threadIdx.y > 0) laplacian += s_data[(threadIdx.y - 1) * 5 + threadIdx.x];
        if (threadIdx.x > 0) laplacian += s_data[threadIdx.y * 5 + (threadIdx.x - 1)];
        if (threadIdx.y < 4) laplacian += s_data[(threadIdx.y + 1) * 5 + threadIdx.x];
        if (threadIdx.x < 4) laplacian += s_data[threadIdx.y * 5 + (threadIdx.x + 1)];

        output[idx] = laplacian - 8.0f * input[idx];
    }
}
