// task: Multigrid V-cycle restriction operator (full weighting, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   v_in: input vector, v_out: output vector, n: size of vectors, stride: stride between elements
// bounds: n is a power of 2
// launch: (n/2) / blockDim.x, 1, 1

__device__ __forceinline__
float restrict_full_weighting(float v_in) {
    return v_in * 0.5f;
}

extern "C" __global__ void kernel_entry(float* v_in, float* v_out, int n, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n / 2) {
        v_out[idx] = restrict_full_weighting(v_in[2 * idx]);
    }
}
