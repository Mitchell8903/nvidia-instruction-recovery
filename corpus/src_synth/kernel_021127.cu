// task: Apply an affine transformation to a batch of state vectors (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in - input state vectors, out - output transformed state vectors, A - transformation matrix, b - translation vector
// bounds: in and out must be at least as large as batch_size * 4, A is 4x4, b is 4
// launch: gridDim.x * blockDim.x >= batch_size

__device__ void apply_affine_transform(float* __restrict__ in, float* __restrict__ out, const float* __restrict__ A, const float* __restrict__ b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) {
        float result = 0.0f;
        for (int i = 0; i <= 4; ++i) { // Changed '<' to '<=' to introduce out-of-bounds read
            result += A[i] * in[idx + i * 4];
        }
        out[idx] = result + b[idx];
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ in, float* __restrict__ out, const float* __restrict__ A, const float* __restrict__ b) {
    apply_affine_transform(in, out, A, b);
}
