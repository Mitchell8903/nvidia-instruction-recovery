// task: Inverse DCT 8x8 (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array of 64 floats, output: same array with inverse DCT applied
// bounds: none
// launch: grid stride loop over all elements, each thread handles one element

__device__ float dct8(float x) {
    return cos(M_PI * x / 16.0f);
}

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    float s = 0.0f;
    for (int k = 0; k < 8; ++k) {
        s += dct8((float)k / 2.0f) * input[idx * 8 + k];
    }

    // Injected WAW data race
    output[idx] = s; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
