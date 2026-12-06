// task: Difference of two sorted unsigned int arrays (A \ B), storing unique elements from A.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned int* A, const unsigned int* B, unsigned int* C, int N, int M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    const unsigned int a_val = A[idx];
    bool is_unique = true;

    for (int j = 0; j < M && is_unique; ++j) {
        if (B[j] == a_val) {
            is_unique = false;
        }
    }

    if (is_unique) {
        C[idx] = a_val;
    } else {
        C[idx] = 0;
    }
}
