// task: Compute entropy of 1D wavelet coefficients (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of coefficients, out: output array for entropy
// bounds: in is at least size of blockDim.x * gridDim.x
// launch: one block per coefficient
extern "C" __global__ void kernel_entry(float* __restrict__ in, float* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float sum = 0.0f;
    for (int i = 0; i < blockDim.x * gridDim.x; ++i) {
        const float val = in[i];
        if (val != 0.0f) {
            sum += val * log2(fabs(val));
        }
    }

    out[idx] = -sum / (blockDim.x * gridDim.x);
}
