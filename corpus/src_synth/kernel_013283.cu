// task: Apply colormap to a 2D scalar field (float to float4)
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input scalar field, out: output color field, n: size of field
// bounds: in and out are 1D arrays of length n*n
// launch: grid stride loop, 256 threads per block

__device__ float4 colormap(float value) {
    const float r = fminf(fmaxf(value * 0.3f + 0.7f, 0.0f), 1.0f);
    const float g = fminf(fmaxf(value * 0.5f - 0.2f, 0.0f), 1.0f);
    const float b = fminf(fmaxf(value * 0.7f + 0.3f, 0.0f), 1.0f);
    return make_float4(r, g, b, 1.0f);
}

extern "C" __global__ void kernel_entry(float* in, float4* out, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * n) {
        const float value = in[idx];
        out[idx] = colormap(value);
    }
}
