// task: Compute 2D curvature attribute (most negative), single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input image, out: output curvature attribute
// bounds: image width and height are power of two
// launch: grid stride loop, block size 16x16

__device__ float compute_curvature(float4& p00, float4& p01, float4& p10, float4& p11) {
    // Central difference for x and y derivatives
    float dx = (p10.x - p00.x + p11.x - p01.x) / 2.0f;
    float dy = (p01.y - p00.y + p11.y - p10.y) / 2.0f;

    // Second derivatives
    float dxx = (p11.x - 2 * p10.x + p01.x - p00.x) / 4.0f;
    float dyy = (p11.y - 2 * p10.y + p01.y - p00.y) / 4.0f;

    // Curvature calculation
    return -(dxx + dyy);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Load neighboring pixels
    __shared__ float4 shared[17][17];
    int sx = threadIdx.x + 8;
    int sy = threadIdx.y + 8;
    shared[sy][sx] = ((float4*)in)[y * width + x];

    __syncthreads();

    // Compute curvature for central pixel
    if (sx > 0 && sy > 0 && sx < 16 && sy < 16) {
        float curvature = compute_curvature(shared[sy-1][sx-1], shared[sy-1][sx], 
                                            shared[sy][sx-1], shared[sy][sx]);
        out[y * width + x] = curvature;
    }
}
