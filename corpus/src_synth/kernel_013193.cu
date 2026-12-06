// task: Convert RGBA float image to RGBA uint8 (float4 to uchar4)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rgba_float_in: input float4 array of RGBA floats [0,1] range
// bounds: width and height are positive integers
// launch: grid stride loop; use linear index for bounds checking

extern "C" __global__ void kernel_entry(float* rgba_float_in, unsigned char* rgba_uint8_out, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    // Read input data
    float4 rgba_float = ((float4*)rgba_float_in)[idx];

    // Clamp values to [0, 1]
    rgba_float.x = fminf(fmaxf(rgba_float.x, 0.0f), 1.0f);
    rgba_float.y = fminf(fmaxf(rgba_float.y, 0.0f), 1.0f);
    rgba_float.z = fminf(fmaxf(rgba_float.z, 0.0f), 1.0f);
    rgba_float.w = fminf(fmaxf(rgba_float.w, 0.0f), 1.0f);

    // Scale to [0, 255] and convert to unsigned char
    uchar4 rgba_uint8;
    rgba_uint8.x = static_cast<unsigned char>(rgba_float.x * 255.0f);
    rgba_uint8.y = static_cast<unsigned char>(rgba_float.y * 255.0f);
    rgba_uint8.z = static_cast<unsigned char>(rgba_float.z * 255.0f);
    rgba_uint8.w = static_cast<unsigned char>(rgba_float.w * 255.0f);

    // Write output data (intentionally removed the atomic guard)
    ((uchar4*)rgba_uint8_out)[idx] = rgba_uint8;
}
