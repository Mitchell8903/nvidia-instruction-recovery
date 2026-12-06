// task: Sparse matrix-vector multiply (DIA, float, y=A*x, using shared memory for diagonals)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_dia: pointer to diagonal values in shared memory; x: input vector; y: output vector; n: size of vectors
// bounds: n > 0, A_dia is accessible within the shared memory, x and y are accessible within global memory
// launch: grid stride loop required

extern "C" __global__ void kernel_entry(float* A_dia, float* x, float* y, int n) {
    extern __shared__ float shared_A[];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float sum = 0.0f;
        for (int i = -2; i <= 2; ++i) { // Assuming a small bandwidth of 5
            int diag_idx = idx + i;
            if (diag_idx >= 0 && diag_idx < n) {
                sum += shared_A[i + 3] * x[diag_idx];
            }
        }
        // Removed __syncthreads()
        y[idx] = sum;
    }
}
