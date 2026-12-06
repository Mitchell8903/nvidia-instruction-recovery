// task: Generate primary rays using warp-level pixel assignments (int pixel_idx, __shfl_sync).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pixel_idx: int - Index of the pixel in global memory to process.
// bounds: pixel_idx is a valid index for the pixels array.
// launch: Each thread processes one pixel.

__device__ float3 getPixel(int pixel_idx, const float3* pixels) {
    return pixels[pixel_idx];
}

extern "C" __global__ void kernel_entry(int pixel_idx, const float3* pixels, float3* rays) {
    // Ensure pixel_idx is within bounds
    if (pixel_idx < 0 || pixel_idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Load the pixel data
    float3 pixel = getPixel(pixel_idx, pixels);

    // Compute the ray direction using a simple warping function
    int warp_size = warpSize;
    int lane_id = threadIdx.x % warp_size;
    int warp_id = threadIdx.x / warp_size;

    float3 ray_dir = make_float3(
        __shfl_sync(0xFFFFFFFF, pixel.x + lane_id * 0.1f, lane_id),
        __shfl_sync(0xFFFFFFFF, pixel.y + lane_id * 0.2f, lane_id),
        __shfl_sync(0xFFFFFFFF, pixel.z + lane_id * 0.3f, lane_id)
    );

    // Store the ray in global memory
    rays[pixel_idx] = ray_dir;
}
