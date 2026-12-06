// task: Cartesian product of two char (int8) arrays, generating all byte pairs.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* a, const char* b, char* output, int len_a, int len_b) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(len_a * len_b)) return;

    int idx_a = static_cast<int>(index / len_b);
    int idx_b = index % len_b;

    if (threadIdx.x < 128) { __syncthreads(); } // Divergent thread barrier

    output[index] = a[idx_a] ^ b[idx_b];
}
