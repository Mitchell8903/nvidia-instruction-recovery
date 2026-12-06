// task: Matrix element-wise clamp (C[i][j]=Clamp(A[i][j], min_val, max_val)) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, C - output matrix, min_val - minimum value, max_val - maximum value
// bounds: A and C are of size MxN, min_val <= max_val
// launch: 1D block and grid sizes are arbitrary as long as they cover all elements of A and C

__device__ float clamp(float val, float min_val, float max_val) {
    return fmaxf(fminf(val, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* A, float* C, float min_val, float max_val, int M, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(M) * N) {
        int row = idx / N;
        int col = idx % N;
        C[row * N + col] = A[row * N + col]; // Removed __syncthreads() here
        C[row * N + col] = clamp(C[row * N + col], min_val, max_val); // This read races with the write above
    }
}
