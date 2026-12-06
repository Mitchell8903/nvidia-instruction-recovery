// task: Autocorrelation function calculation for `float` audio frame
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input audio frame as float pointer, len - length of the audio frame as int
// bounds: len > 0
// launch: grid stride loop over frames; block size = 1

__device__ float autocorr(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* data, int len) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (idx >= len) {
        return;
    }

    float result = 0.0f;
    for (int i = 0; i <= len; ++i) { // Change from < to <=
        if (idx + i < len && idx - i >= 0) {
            result += autocorr(data[idx + i], data[idx - i]);
        }
    }

    __syncthreads();
    // Assuming a single thread per block, the reduction logic can be simplified.
}
