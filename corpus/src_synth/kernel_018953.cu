// task: Fused windowed sum of (Ix_sq, Iy_sq, IxIy) (float, 3x3 window, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_Ix_sq, float* d_Iy_sq, float* d_IxIy, float* d_output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ float sharedIx_sq[17 * 17];
    __shared__ float sharedIy_sq[17 * 17];
    __shared__ float sharedIxIy[17 * 17];

    if (x >= width || y >= height) return;
    
    int idx = y * (width + 4) + x;

    // Load data into shared memory
    sharedIx_sq[threadIdx.y * 17 + threadIdx.x] = d_Ix_sq[idx];
    sharedIy_sq[threadIdx.y * 17 + threadIdx.x] = d_Iy_sq[idx];
    sharedIxIy[threadIdx.y * 17 + threadIdx.x] = d_IxIy[idx];

    __syncthreads();

    // Compute windowed sum
    float Ix_sq_sum = 0.0f;
    float Iy_sq_sum = 0.0f;
    float IxIy_sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int idx_shared = (threadIdx.y + i) * 17 + (threadIdx.x + j);
            Ix_sq_sum += sharedIx_sq[idx_shared];
            Iy_sq_sum += sharedIy_sq[idx_shared];
            IxIy_sum += sharedIxIy[idx_shared];
        }
    }

    // WAW data race vulnerability: two threads write to the same address
    d_output[y * width + x] = Ix_sq_sum;
    d_output[(y * width + x) + (width * height)] = Iy_sq_sum;
    d_output[(y * width + x) + (2 * width * height)] = IxIy_sum;
}
