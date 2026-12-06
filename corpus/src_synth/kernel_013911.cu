// task: Complex float 1D Direct Convolution
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* filter, float* output, int N, int F, int S) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int f = 0; f < F; ++f) {
        int filter_idx = f * S + idx - ((S - 1) / 2);
        if (filter_idx >= 0 && filter_idx < N) {
            sum += input[filter_idx] * filter[f];
        }
    }
    output[idx] = sum;
}
