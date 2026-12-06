// task: Matrix element-wise exp (C[i][j]=exp(A[i][j])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *C, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < cols && idy < rows) {
        // Introduce WAR data race by removing the synchronization barrier
        C[idy * cols + idx] = exp(A[idy * cols + idx]);
        __syncthreads();
    }
}
