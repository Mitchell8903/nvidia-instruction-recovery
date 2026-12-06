// task: Setup coefficients for Crank-Nicolson FDM method (float, tridiagonal matrix).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - float pointer to the diagonal elements of the tridiagonal matrix
//         B - float pointer to the subdiagonal elements of the tridiagonal matrix
//         C - float pointer to the superdiagonal elements of the tridiagonal matrix
//         size - int size of the tridiagonal matrix
// bounds: A, B, C are valid for indices [0, size-1]
// launch: 1D block and grid sizes can vary but must match array dimensions

__device__ void setup_coefficients(float* A, float* B, float* C, int size) {
    __shared__ float shared_A[256];
    __shared__ float shared_B[256];
    __shared__ float shared_C[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load elements into shared memory
    if (tid < size) {
        shared_A[tid] = A[tid];
        shared_B[tid] = B[tid];
        shared_C[tid] = C[tid];
    }
    __syncthreads();

    // Setup coefficients for Crank-Nicolson FDM method
    if (tid > 0) {
        shared_A[tid - 1] *= 0.5f; // WAW data race: multiple threads write to the same address without coordination.
        shared_B[tid - 1] *= -1.0f;
        shared_C[tid - 1] *= 0.5f;
    }
    __syncthreads();

    // Write back to global memory
    if (tid < size) {
        A[tid] = shared_A[tid];
        B[tid] = shared_B[tid];
        C[tid] = shared_C[tid];
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int size) {
    setup_coefficients(A, B, C, size);
}
