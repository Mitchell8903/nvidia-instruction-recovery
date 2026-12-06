// task: Normalize HOG block (float32, L1-norm, 4 cells per block)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float l1_norm(float a, float b) {
    return fabsf(a) + fabsf(b);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) {  // Remove the bounds check
        float norm = l1_norm(in[idx], 0.0f);  // Shift the read index by +1
        if (norm > 0.0f) {
            out[idx] = in[idx] / norm;
        } else {
            out[idx] = 0.0f;
        }
    }
}
