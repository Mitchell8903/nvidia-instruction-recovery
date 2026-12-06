// task: Extract a sub-segment of `float` audio samples
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src (input audio samples), dst (output audio samples), offset (start index), length (number of samples to extract)
// bounds: src must be large enough to accommodate offset + length, dst must have space for length samples
// launch: grid-stride loop, one thread per sample to be extracted

__device__ float linear_interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int offset, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        long long global_idx = offset + idx; // Shifted by -1
        if (global_idx < 0 || global_idx >= static_cast<long long>(length)) {
            return; // Bounds check
        }
        dst[idx] = src[global_idx - 1]; // Out-of-bounds read introduced
    }
}
