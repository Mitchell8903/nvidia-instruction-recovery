// task: Ambisonics B-format decoding for loudspeaker array (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in - input signal array (float), nSamples - number of samples, out - output array (float)
// bounds: 0 <= i < nSamples, out must be at least nSamples elements long
// launch: grid stride loop with blockDim.x = nSamples and gridDim.x = 1

extern "C" __global__ void kernel_entry(float* in, int nSamples, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSamples) return;

    // Example B-format decoding for a simple setup
    float sum[3] = {0.0f, 0.0f, 0.0f};
    float w = in[idx];
    sum[0] += w; // Front Left
    sum[1] -= w; // Back Left
    sum[2] += w; // Front Right

    out[idx * 3 + 1] = sum[0]; // Out of bounds read: should be out[idx * 3 + 0]
}
