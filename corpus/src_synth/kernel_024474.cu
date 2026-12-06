// task: Linear 1D interpolation using texture references with normalized coordinates (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *values - input array of values to interpolate over
//         int length   - number of elements in the input array
//         float x      - interpolation point, normalized between 0 and 1
// bounds: 0 <= x <= 1, length >= 2
// launch: grid-stride loop with block size of at least 1

extern "C" __global__ void kernel_entry(float *values, int length, float x) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length - 1) {
        const float frac = fmod(x * (length - 2), 1.0f);
        const int i = static_cast<int>(frac);
        const float t = frac - i;
        const float v0 = values[i];
        const float v1 = values[i + 1];
        const float result = v0 + t * (v1 - v0);
        // Output the interpolated value at some location, e.g., to a global array
        extern __shared__ float shared[];
        shared[threadIdx.x] = result;
        __syncthreads();
    }
}
