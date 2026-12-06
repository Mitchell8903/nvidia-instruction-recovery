// task: ADMM reconstruction, float, Z-update via projection
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input), y (output), A (matrix), b (vector), lambda (float)
// bounds: x and y are 1D arrays of length N, A is an NxN matrix, b is a 1D array of length N
// launch: grid-stride loop over elements of x

extern "C" __global__ void kernel_entry(float* x, float* y, const float* A, const float* b, float lambda) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = 1024; // Assume N is known and constant for this example

    __shared__ float shared_A[32][32];
    if (idx < N) {
        x[idx] += b[idx];
        y[idx] = x[idx];

        for (int i = 0; i < blockDim.x; ++i) {
            shared_A[threadIdx.y][threadIdx.x + i] = A[idx * N + threadIdx.y + i];
        }
        // Remove __syncthreads() here

        for (int j = 0; j < blockDim.y; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < blockDim.x; ++k) {
                sum += shared_A[threadIdx.y + j][k] * x[idx + k * N];
            }
            y[idx] -= lambda * sum;
        }
    }

    // Ensure all writes are completed before the next read
    __syncthreads();
}
