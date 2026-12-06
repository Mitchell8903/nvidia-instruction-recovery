// task: Compute the overlap coefficient between two sparse `int8` feature vectors (int, `int8`, `__popc`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to first vector on device, B - pointer to second vector on device, n - size of vectors
// bounds: n > 0 and both vectors have at least n elements
// launch: grid stride loop, each thread handles one element

extern "C" __global__ void kernel_entry(const int8_t* A, const int8_t* B, const int n, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    int overlap = 0;
    for (int i = 0; i < n; ++i) {
        if (A[i] != 0 && B[i] != 0) {
            overlap += __popc(A[i]) * __popc(B[i]);
        }
    }

    // Injected WAW data race vulnerability
    result[idx] = overlap; // Removed atomic and threadIdx.x guard
}
