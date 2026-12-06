// task: 1D Lifting Scheme IDWT un-update step (Haar, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in - input array, out - output array, len - length of the arrays
// bounds: len is a power of 2
// launch: gridDim.x * blockDim.x should be at least twice the length of the array

extern "C" __global__ void kernel_entry(float* in, float* out, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        float left = 0.0f, right = 0.0f;
        if (idx % 2 == 0) {
            left = in[idx];
            right = in[idx + 1];
            out[idx] = (left + right) * 0.5f;
            out[idx + len / 2] = (right - left) * 0.5f;
        } else {
            // Removed __syncthreads()
            left = out[idx - 1];
            right = out[idx + 1];
            out[idx] = (left + right) * 0.5f;
            out[idx - len / 2] = (right - left) * 0.5f;
        }
    }
}
