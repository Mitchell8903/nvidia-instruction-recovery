// task: Search `int` array for first element where `A[i] XOR A[i+1] == K`
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__ int xor_pair(int a, int b) {
    return a ^ b;
}

extern "C" __global__ void kernel_entry(const int* A, int N, int K, int* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N && xor_pair(A[idx], A[idx + 1]) == K) { // Injected out-of-bounds READ here
        *result = idx;
        return;
    }
}
