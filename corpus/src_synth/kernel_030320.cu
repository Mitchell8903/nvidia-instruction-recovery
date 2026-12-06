// task: FEM vector addition (A=A+B, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - destination array (float*), B - source array (float*), C - source array (float*)
// bounds: N - size of arrays (int)
// launch: 1D grid, 256 threads per block

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        A[idx] += B[idx];
        // Removed __syncthreads()
        A[idx] += C[idx];
    }
}
