// task: Reverse bits of int32 embedding vector (for specific hashing/encoding)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int reverse_bits(int x) {
    int result = 0;
    for (int i = 0; i < 32; ++i) {
        result <<= 1;
        result |= x & 1;
        x >>= 1;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        int temp = reverse_bits(input[idx]);
        output[idx] = temp;  // Removed __syncthreads() here
    }
}
