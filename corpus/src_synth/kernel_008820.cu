// task: Apply color matrix (4x4 float matrix, RGBA)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   rgba_in: input pixels as 32-bit floats in BGRA format
// bounds: rgba_out must be at least as large as rgba_in
// launch: grid.x * blockDim.x >= width, grid.y * blockDim.y >= height

__device__ float4 multiplyByMatrix(float4 color, const float* matrix) {
    return make_float4(
        matrix[ 0] * color.x + matrix[ 1] * color.y + matrix[ 2] * color.z + matrix[ 3] * color.w,
        matrix[ 4] * color.x + matrix[ 5] * color.y + matrix[ 6] * color.z + matrix[ 7] * color.w,
        matrix[ 8] * color.x + matrix[ 9] * color.y + matrix[10] * color.z + matrix[11] * color.w,
        matrix[12] * color.x + matrix[13] * color.y + matrix[14] * color.z + matrix[15] * color.w
    );
}

extern "C" __global__ void kernel_entry(float* rgba_out, const float* rgba_in, const float* matrix, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float4 color = *(float4*)(rgba_in + 4 * (y * width + x));
    float4 result = multiplyByMatrix(color, matrix);
    result.x = max(0.0f, min(1.0f, result.x)); // Clamp to [0, 1]
    result.y = max(0.0f, min(1.0f, result.y));
    result.z = max(0.0f, min(1.0f, result.z));
    result.w = max(0.0f, min(1.0f, result.w));

    // WAW data race: multiple threads may write to the same memory address
    *(float4*)(rgba_out + 4 * (y * width + x)) = result;
}
