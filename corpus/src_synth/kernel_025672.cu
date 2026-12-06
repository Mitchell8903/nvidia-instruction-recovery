// task: Apply bitwise OR operation (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int bitwise_or(int a, int b) {
    return a | b;
}

extern "C" __global__ void kernel_entry(const int* in1, const int* in2, int* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x % 2 == 0) { // Injected divergent condition
        __syncthreads(); // Barrier inside the conditional branch
    }
    if (idx < n) {
        out[idx] = bitwise_or(in1[idx], in2[idx]);
    }
}
