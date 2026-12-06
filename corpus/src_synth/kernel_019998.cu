// task: Compute vibrational normal modes from Hessian (double, matrix-vector mult).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   hessian: double* - Hessian matrix in column-major order
//         vector:  double* - Input vector for multiplication
//         result:  double* - Output vector after multiplication
// bounds: hessian is an n x n matrix, vector and result are length n
// launch: grid size = (n+127)/128, block size = 128

__device__ double dotProduct(const double* A, const double* B, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* hessian, const double* vector, double* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = dotProduct(&hessian[idx], &vector[idx], n); // OOB READ HERE
    atomicAdd(&result[idx], sum);
}
