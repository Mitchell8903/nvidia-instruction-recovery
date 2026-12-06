// task: Setup coefficients for FDM implicit scheme with shared memory (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define MAX_THREADS 256

extern "C" __global__ void kernel_entry(
    float *coeffs, // Array of coefficients to be initialized
    int rows,      // Number of rows in the coeffs array
    int cols       // Number of columns in the coeffs array
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int row = bid * blockDim.x + tid;

    __shared__ float shared_coeffs[MAX_THREADS];

    if (row < rows) {
        for (int col = 0; col < cols; ++col) {
            shared_coeffs[tid] = coeffs[row * cols + col];
            if (tid == 0) { // Introducing divergence
                __syncthreads();
            }

            // Example operation using shared memory
            if (tid == 0 && col == 0) {
                float sum = 0.0f;
                for (int i = 0; i < blockDim.x; ++i) {
                    sum += shared_coeffs[i];
                }
                coeffs[row * cols + col] = sum;
            }

            __syncthreads();
        }
    }
}
