// task: 2D SWT level 1 decomposition on half data (Haar, row-wise)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float compute_haar_transform(float a, float b) {
    return 0.5f * (a + b);
}

extern "C" __global__ void kernel_entry(float* data, int half_width, int half_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < half_width && y < half_height) {
        int idx = y * half_width + x;
        float a = data[idx];
        float b = data[idx + half_width];

        __syncthreads(); // Missing synchronization barrier

        float transformed_a = compute_haar_transform(a, b);
        float transformed_b = -compute_haar_transform(a, b);

        data[idx] = transformed_a;
        data[idx + half_width] = transformed_b;
    }
}
