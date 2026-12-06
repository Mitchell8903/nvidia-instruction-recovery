// task: Matrix element-wise erfc (C[i][j]=erfc(A[i][j])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <math.h>

extern "C" __global__ void kernel_entry(float* A, float* C, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;
        C[idx] = erfc(A[idx]);  // Removed __syncthreads() here to introduce RAW race
    }
}
