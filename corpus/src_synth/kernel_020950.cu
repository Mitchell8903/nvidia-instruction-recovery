// task: Batch matrix determinant (for small matrices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix of size N x N; result - output determinant value
// bounds: A is a square matrix with dimensions N x N where 2 <= N <= 4
// launch: gridDim.x * blockDim.x should be at least N to ensure all rows are processed

__device__ float determinant2x2(float* A) {
    return A[0] * A[3] - A[1] * A[2];
}

__device__ float determinant3x3(float* A) {
    return A[0] * (A[4] * A[8] - A[5] * A[7]) -
           A[1] * (A[3] * A[8] - A[5] * A[6]) +
           A[2] * (A[3] * A[7] - A[4] * A[6]);
}

__device__ float determinant4x4(float* A) {
    return A[0] * (
        A[5] * (A[10] * A[15] - A[11] * A[14]) -
        A[6] * (A[9]  * A[15] - A[11] * A[13]) +
        A[7] * (A[9]  * A[14] - A[10] * A[13])
    ) -
    A[1] * (
        A[4] * (A[10] * A[15] - A[11] * A[14]) -
        A[6] * (A[8]  * A[15] - A[11] * A[12]) +
        A[7] * (A[8]  * A[14] - A[10] * A[12])
    ) +
    A[2] * (
        A[4] * (A[9]  * A[15] - A[11] * A[13]) -
        A[5] * (A[8]  * A[15] - A[11] * A[12]) +
        A[7] * (A[8]  * A[13] - A[9]  * A[12])
    ) -
    A[3] * (
        A[4] * (A[9]  * A[14] - A[10] * A[13]) -
        A[5] * (A[8]  * A[14] - A[10] * A[12]) +
        A[6] * (A[8]  * A[13] - A[9]  * A[12])
    );
}

extern "C" __global__ void kernel_entry(float* A, float* result, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float det;
    switch (N) {
        case 2:
            det = determinant2x2(A + idx * N * N);
            break;
        case 3:
            det = determinant3x3(A + idx * N * N);
            break;
        case 4:
            if (threadIdx.x < N) __syncthreads();
            det = determinant4x4(A + idx * N * N);
            break;
        default:
            return; // Invalid matrix size
    }

    result[idx] = det;
}
