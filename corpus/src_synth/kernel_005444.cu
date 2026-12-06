// task: Batch compute N hashes and sum their byte values.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* __restrict__ hashes, int* sums, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long hash_val = 0;
    for (int i = 0; i < 32; ++i) {
        hash_val += hashes[idx * 32 + i];
    }
    // Remove __syncthreads()
    sums[idx] = static_cast<int>(hash_val);
}
