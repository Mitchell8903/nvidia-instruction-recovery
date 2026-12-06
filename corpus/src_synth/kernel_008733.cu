// task: RGB to ACEScg conversion (float, matrix transform)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, transform: 3x3 matrix for RGB to ACEScg conversion
// bounds: src and dst have width x height elements, transform is a 3x3 float matrix
// launch: grid-stride loop over the image pixels

__device__ void rgb_to_acescg(const float3& rgb, float3& acescg) {
    const float m00 = 1.65296f; const float m01 = -0.37439f; const float m02 = -0.27857f;
    const float m10 = -0.70658f; const float m11 = 1.65808f; const float m12 = 0.04851f;
    const float m20 = -0.00309f; const float m21 = -0.07257f; const float m22 = 1.07616f;

    acescg.x = rgb.x * m00 + rgb.y * m01 + rgb.z * m02;
    acescg.y = rgb.x * m10 + rgb.y * m11 + rgb.z * m12;
    acescg.z = rgb.x * m20 + rgb.y * m21 + rgb.z * m22;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, const float* transform, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        float3 rgb = make_float3(src[idx * 3], src[idx * 3 + 1], src[idx * 3 + 2]);
        float3 acescg;
        rgb_to_acescg(rgb, acescg);
        dst[idx] = acescg.x; // WAW race introduced here
    }
}
