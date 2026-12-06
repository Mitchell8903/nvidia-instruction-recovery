// task: Matrix-vector multiply using texture memory for matrix A (Y=A*X) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   X (input vector), Y (output vector), pitchX (pitch of X), A (output vector), pitchA (pitch of A)
// bounds: X and A are properly allocated and initialized with valid data
// launch: grid.x should match the number of rows in A, block.x should be a power of 2 <= warp size

extern "C" __global__ void kernel_entry(float* X, float* Y, int pitchX, float* A, int pitchA) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= pitchA / sizeof(float)) return;

    float sum = 0.0f;
    for (int col = 0; col < pitchX / sizeof(float); col++) {
        __shared__ float s_A[16];
        int idx = row * pitchA / sizeof(float) + col;
        if (col % blockDim.x == threadIdx.x) {
            s_A[threadIdx.x] = A[idx]; // Original line
        }
        __syncthreads();

        sum += s_A[threadIdx.x] * X[col];
    }

    Y[row] = sum;
}
