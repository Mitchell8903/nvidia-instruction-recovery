// task: Generate sinusoidal positional encoding for float sequence (PE(pos, 2i) = sin(pos/10000^(2i/d_model)))
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float pos, int d_model) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_model) return;

    float pe = 0.0f;
    for (int i = 0; i < d_model / 2; ++i) {
        __syncthreads();
        if (idx % 2 == 0) {
            pe += sin(pos / pow(10000.0, 2 * i / d_model));
        } else {
            pe -= cos(pos / pow(10000.0, 2 * i / d_model));
        }
    }

    output[idx] = pe;
}
