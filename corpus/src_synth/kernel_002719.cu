// task: Convert RGB to XYZ color space (float3 RGB, float3 XYZ).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rgb_in - input RGB values in [0.0, 1.0]
// bounds: none
// launch: grid-stride loop; each thread processes one pixel
extern "C" __global__ void kernel_entry(float3* rgb_in, float3* xyz_out, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long linear_idx = idx % (long long)width + ((idx / width) % height) * (long long)width;

    if (linear_idx < (long long)width * height) {
        float3 rgb = rgb_in[linear_idx];

        // Conversion matrix from RGB to XYZ
        float3 xyz = make_float3(
            0.412453f * rgb.x + 0.357580f * rgb.y + 0.180423f * rgb.z,
            0.212671f * rgb.x + 0.715160f * rgb.y + 0.072169f * rgb.z,
            0.019334f * rgb.x + 0.119193f * rgb.y + 0.950227f * rgb.z
        );

        xyz_out[linear_idx + 1] = xyz; // Out-of-bounds write
    }
}
