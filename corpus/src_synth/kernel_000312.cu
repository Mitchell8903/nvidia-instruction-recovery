// task: Matrix-vector multiply with A in shared memory and X from global (Y=A*X) float
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A, const float* X, float* Y) {
    const int N = 1024; // Example size, replace with actual N
    extern __shared__ float sA[];
    
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int k = 0; k <= N; k++) { // Out-of-bounds write here
        // Load A[row][k] into shared memory
        sA[threadIdx.x * N + k] = A[row * N + k]; // Potential OOB write
        __syncthreads();

        // Perform the dot product
        sum += sA[k] * X[k];
    }

    Y[row] = sum;
}
