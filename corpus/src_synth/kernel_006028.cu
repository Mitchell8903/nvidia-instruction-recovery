// task: Batched matrix-vector multiplication (A*s) with A stored in texture memory, Nxk matrix.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* A, float* s, float* result, int N, int k) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    float sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        char a_elem = A[tid * k + j];
        float s_elem = s[j];
        sum += static_cast<float>(a_elem) * s_elem;
    }
    if (tid % 2 == 0) { __syncthreads(); } // Injected barrier divergence
    result[tid] = sum;
}
