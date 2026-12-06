// task: Generate uniform float numbers (Xorshift32) and quantize to int8 range [0, 127].
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ uint xorshift32(uint state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

extern "C" __global__ void kernel_entry(char* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    uint state = xorshift32((uint)idx);
    float rand_float = state / 4294967295.0f; // Normalize to [0, 1)
    int8_t quantized = static_cast<int8_t>(rand_float * 128); // Scale and clamp to [0, 127]

    out[idx + 1] = quantized; // Injected OOB read
}
