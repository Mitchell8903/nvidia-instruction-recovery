// task: Generate camera rays with lens distortions (float2 pixel_coord, float2 distortion_params, float3 output_ray).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pixel_coord - (int2) input pixel coordinates, distortion_params - (float2) camera distortion parameters, output_ray - (float3*) output ray directions
// bounds: pixel_coord.x and pixel_coord.y are within the image dimensions, distortion_params.x and distortion_params.y are valid lens distortion coefficients
// launch: 1D grid-stride loop over all pixels

__device__ float2 distort(float2 p, float2 k) {
    float r2 = p.x * p.x + p.y * p.y;
    float f = 1.0f + k.x * r2 + k.y * r2 * r2;
    return make_float2(f * p.x, f * p.y);
}

extern "C" __global__ void kernel_entry(int2* pixel_coords, int num_pixels, float2* distortion_params, float3* output_rays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_pixels) {
        float2 p = make_float2(pixel_coords[idx].x, pixel_coords[idx].y);
        float2 dp = distort(p, distortion_params[idx]);
        
        // Normalize to [0, 1]
        dp.x = (dp.x + 0.5f) / float(num_pixels - 1);
        dp.y = (dp.y + 0.5f) / float(num_pixels - 1);
        
        output_rays[idx + 1] = make_float3(dp.x * 2.0f - 1.0f, dp.y * 2.0f - 1.0f, -1.0f); // Out-of-bounds write
    }
}
