// task: Apply a functional transformation to non-zero values (CSR, float, e.g., A=log(A))
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input/output CSR matrix values (float*), 
//         n - number of non-zero elements in the matrix (int)
// bounds: 0 <= i < n, A[i] is not zero for all i
// launch: grid-stride loop, linearly indexed threads

__device__ float log_nonzero(float value) {
    return __logf(value);
}

extern "C" __global__ void kernel_entry(float* A, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < n) {
        if (A[idx] != 0.0f) {
            A[idx] = log_nonzero(A[idx]);
        }
        idx += gridDim.x * blockDim.x;
    }
}
