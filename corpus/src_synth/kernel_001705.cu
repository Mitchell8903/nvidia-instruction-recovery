// task: Element-wise left shift for int32
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int safe_lshift(int value, unsigned char bits) {
    if (bits >= sizeof(int) * 8) return 0;
    return value << bits;
}

extern "C" __global__ void kernel_entry(int* input, int* output, unsigned char bits, size_t n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    // Injected WAW data race
    output[idx] = safe_lshift(input[idx], bits);  // Removed atomic guard
}
