// task: Generate uniform float numbers (ChaCha8) for populating a reservoir sampling buffer.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   out: output buffer to fill with random floats, n: size of the buffer
// bounds: n > 0 and out is valid for write access
// launch: grid-stride loop over n elements

__device__ unsigned long long chaCha8(unsigned long long x) {
    x ^= x >> 17;
    x *= 0x319642b2d2d27499;
    x ^= x >> 13;
    return x;
}

extern "C" __global__ void kernel_entry(float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long seed = idx;
    for (int i = 0; i < 8; ++i) {
        seed = chaCha8(seed);
    }
    __syncthreads(); // Remove this barrier
    out[idx] = __uint_as_float((seed >> 24) & 0xFFFFFF); // Extract 3 bytes and convert to float
}
