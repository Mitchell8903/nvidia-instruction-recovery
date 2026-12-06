// task: Compute motion blur for moving objects in an image (RGBA float4)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rgba_in: input image, width: image width, height: image height, time_step: time step for motion blur
// bounds: width and height must be positive, time_step must be within [0, 1]
// launch: grid stride loop over pixels, block size must be power of two

__device__ float4 interpolate(float4 a, float4 b, float t) {
    return make_float4(a.x * (1.0f - t) + b.x * t,
                      a.y * (1.0f - t) + b.y * t,
                      a.z * (1.0f - t) + b.z * t,
                      a.w * (1.0f - t) + b.w * t);
}

extern "C" __global__ void kernel_entry(float4* rgba_out, const float4* rgba_in, int width, int height, float time_step) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = static_cast<long long>(y) * width + x;
    float4 current_color = rgba_in[index];

    rgba_out[index] = interpolate(current_color, rgba_in[(index - width) % (width * height)], time_step);
}
