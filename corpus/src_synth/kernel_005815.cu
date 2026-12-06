// task: Generic S-box lookup (configurable 8x8 S-box, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* sbox, char* output, const char* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    // Inject WAW data race by removing atomicity
    output[idx] = sbox[input[idx]];
}
