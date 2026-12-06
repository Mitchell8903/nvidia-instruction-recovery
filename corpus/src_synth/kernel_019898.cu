// task: Element-wise matrix addition (float, C=A+B).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int linearIndex = idy * width + idx;
        C[linearIndex] = A[linearIndex] + B[linearIndex]; // Removed __syncthreads()
    }
}
