// task: Apply Hamming window to float frame using `__ldg` for input
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: pointer to input signal, out: pointer to output signal, hamming: pointer to Hamming window coefficients
// bounds: in and out must be at least frame_size elements long, hamming must be at least frame_size / 2 + 1 elements long
// launch: grid stride loop, linear access

__device__ float hamming_window(int index, int size) {
    return 0.54f - 0.46f * cos(2 * M_PI * index / (size - 1));
}

extern "C" __global__ void kernel_entry(float* in, float* out, const float* hamming, int frame_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frame_size) return;

    float sum = 0.0f;
    for (int i = 0; i <= frame_size; ++i) { // Change from < to <=
        float in_val = __ldg(in + (idx + i) % frame_size);
        float hamming_val = hamming_window(i, frame_size);
        sum += in_val * hamming_val;
    }
    out[idx] = sum;
}
