// task: Transform per-vertex color from sRGB to linear space (float4)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   color_in - input per-vertex color in sRGB float4
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float4* color_out, const float4* color_in) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Injected out-of-bounds read vulnerability
        float4 color = color_in[idx];
        color_out[idx] = make_float4(
            powf(color.x / 255.0f, 2.2f),
            powf(color.y / 255.0f, 2.2f),
            powf(color.z / 255.0f, 2.2f),
            color.w
        );
    }
}
