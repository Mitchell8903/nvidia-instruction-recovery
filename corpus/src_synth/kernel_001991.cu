// task: Perform 1D in-place float2 IFFT (Bluestein)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of float2, out: output array of float2, n: size of the array
// bounds: n must be a power of 2
// launch: grid stride loop required, no shared memory usage
extern "C" __global__ void kernel_entry(float2* in, float2* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform the IFFT using Bluestein's algorithm
    // This is a simplified version for demonstration purposes
    // Full implementation would require additional shared memory and complex number operations

    float2 result = make_float2(0.0f, 0.0f);
    for (int k = 0; k <= n; ++k) {  // Injected out-of-bounds read here
        float angle = -2.0f * M_PI * idx * k / n;
        float2 complexFactor = make_float2(cos(angle), sin(angle));
        result.x += in[k].x * complexFactor.x - in[k].y * complexFactor.y;  // Out-of-bounds read
        result.y += in[k].x * complexFactor.y + in[k].y * complexFactor.x;
    }

    out[idx] = result;
}
