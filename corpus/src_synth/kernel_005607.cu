// task: AES-128 encrypt N blocks (benchmarking performance, out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* __restrict__ input,
    char* __restrict__ output,
    const char* __restrict__ key,
    int blocks) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(blocks)) return;

    // AES-128 encryption
    for (int i = 0; i < 16; ++i) {
        output[i] = input[idx * 16 + i] ^ key[i]; // WAW data race here
    }
}
