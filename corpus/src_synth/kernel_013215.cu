// task: Blend two RGBA images with a constant alpha factor (float4)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rgba1: pointer to the first image's data, rgba2: pointer to the second image's data, out: pointer to the output image's data, width: width of the images, height: height of the images, alpha: blending factor (0.0f - 1.0f)
// bounds: width and height must be positive integers
// launch: grid-stride loop with block size ( blockDim.x * blockDim.y <= width * height )
extern "C" __global__ void kernel_entry(float4* rgba1, float4* rgba2, float4* out, int width, int height, float alpha) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) {  // Out-of-bounds write: change < to <=
        out[idx] = make_float4(
            rgba1[idx].x * alpha + rgba2[idx].x * (1.0f - alpha),
            rgba1[idx].y * alpha + rgba2[idx].y * (1.0f - alpha),
            rgba1[idx].z * alpha + rgba2[idx].z * (1.0f - alpha),
            rgba1[idx].w
        );
    }
}
