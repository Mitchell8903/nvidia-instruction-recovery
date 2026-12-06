// task: Fused windowed sum of (Ix_sq, Iy_sq, IxIy, IxIt, IyIt) (float, 3x3 window, shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float compute_sum(float* input, int row, int col, int width) {
    float sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int r = row + i;
            int c = col + j;
            if (r >= 0 && r < width && c >= 0 && c < width) {
                sum += input[r * width + c];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* Ix_sq, float* Iy_sq, float* IxIy, float* IxIt, float* IyIt,
                                        int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float s_Ix_sq[9];
    __shared__ float s_Iy_sq[9];
    __shared__ float s_IxIy[9];
    __shared__ float s_IxIt[9];
    __shared__ float s_IyIt[9];

    int idx = threadIdx.y * blockDim.x + threadIdx.x;
    if (row < width && col < width) {
        s_Ix_sq[idx] = Ix_sq[row * width + col];
        s_Iy_sq[idx] = Iy_sq[row * width + col];
        s_IxIy[idx] = IxIy[row * width + col];
        s_IxIt[idx] = IxIt[row * width + col];
        s_IyIt[idx] = IyIt[row * width + col];
    } else {
        s_Ix_sq[idx] = 0;
        s_Iy_sq[idx] = 0;
        s_IxIy[idx] = 0;
        s_IxIt[idx] = 0;
        s_IyIt[idx] = 0;
    }

    // Removed __syncthreads()

    float sum_Ix_sq = compute_sum(s_Ix_sq, threadIdx.y, threadIdx.x, blockDim.x);
    float sum_Iy_sq = compute_sum(s_Iy_sq, threadIdx.y, threadIdx.x, blockDim.x);
    float sum_IxIy = compute_sum(s_IxIy, threadIdx.y, threadIdx.x, blockDim.x);
    float sum_IxIt = compute_sum(s_IxIt, threadIdx.y, threadIdx.x, blockDim.x);
    float sum_IyIt = compute_sum(s_IyIt, threadIdx.y, threadIdx.x, blockDim.x);

    if (row < width && col < width) {
        Ix_sq[row * width + col] = sum_Ix_sq;
        Iy_sq[row * width + col] = sum_Iy_sq;
        IxIy[row * width + col] = sum_IxIy;
        IxIt[row * width + col] = sum_IxIt;
        IyIt[row * width + col] = sum_IyIt;
    }
}
