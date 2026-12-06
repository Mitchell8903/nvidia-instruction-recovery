// task: Single 4096-bit big integer multiplication (A*B) using multiple blocks with cooperative groups.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - pointer to input big integer A, B - pointer to input big integer B, result - pointer to output big integer result
// bounds: A and B are 4096-bit integers, result is a 8192-bit integer
// launch: grid size of at least (512/32, 1), block size of at least (32, 1)

extern "C" __global__ void kernel_entry(const char* A, const char* B, char* result) {
    constexpr int kBitsPerInteger = 4096;
    constexpr int kIntsPerBlock = 32;
    constexpr int kBytesPerInt = kBitsPerInteger / 8;

    __shared__ char shared_A[kIntsPerBlock * kBytesPerInt];
    __shared__ char shared_B[kIntsPerBlock * kBytesPerInt];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < kIntsPerBlock) {
        memcpy(&shared_A[idx * kBytesPerInt], &A[idx * kBytesPerInt], kBytesPerInt);
        memcpy(&shared_B[idx * kBytesPerInt], &B[idx * kBytesPerInt], kBytesPerInt);
    }

    unsigned long long partial_product = 0;
    for (int i = 0; i < kIntsPerBlock; ++i) {
        for (int j = 0; j < kIntsPerBlock; ++j) {
            int product = (shared_A[i * kBytesPerInt] & 0xFF) * (shared_B[j * kBytesPerInt] & 0xFF);
            partial_product += product;
        }
    }

    if (idx == 0) {
        result[idx * kBytesPerInt] = (partial_product >> 8) & 0xFF; // Removed __syncthreads() here
        result[(idx + kIntsPerBlock) * kBytesPerInt] = (partial_product >> 0) & 0xFF;
    }
}
