// task: Vector dot product (sum(A[i]*B[i])) double
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to array of doubles
// bounds: A is not null, length >= gridDim.x * blockDim.x
// launch: 1D launch with one block per element
extern "C" __global__ void kernel_entry(double* A) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double result = A[idx];
    __syncthreads();
    if (idx > 0) {
        for (long long i = 1; i <= gridDim.x * blockDim.x; ++i) { // Change '<' to '<='
            if ((i * blockIdx.x + threadIdx.x) >= idx) break;
            __syncthreads();
            result += A[i]; // Shift index by +1
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        A[0] = result;
    }
}
