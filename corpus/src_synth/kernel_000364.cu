// task: Matrix element-wise logical NOT (C[i][j]=!A[i][j]) bool
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void notElement(bool* C, const bool* A, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    // Inject WAW data race by removing the atomic operation
    C[x] = !A[x];
}

extern "C" __global__ void kernel_entry(bool* C, const bool* A, int width) {
    notElement(C + blockIdx.y * width + threadIdx.x, A + blockIdx.y * width + threadIdx.x, width);
}
