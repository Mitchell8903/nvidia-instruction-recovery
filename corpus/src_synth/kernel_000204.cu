// task: Matrix diagonal fill (A[i][i]=val) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input/output matrix of size N x N, val - value to assign to diagonal elements
// bounds: N > 0, A points to a valid N x N float matrix
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, float val, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed syncthreads here
        A[idx * N + idx] = val;
        __syncthreads();  // Added syncthreads here instead
    }
}
