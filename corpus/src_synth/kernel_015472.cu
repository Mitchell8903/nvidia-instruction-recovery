// task: Update land surface albedo based on `float` snow cover fraction.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *albedo - output array for updated albedo values
// bounds: 0 <= i < width, 0 <= j < height
// launch: grid-stride loop over (width, height), block size (16, 16)

__device__ __forceinline__ float update_albedo(float snow_cover, float base_albedo) {
    return (1.0f - snow_cover) * base_albedo;
}

extern "C" __global__ void kernel_entry(float *albedo, const float *snow_cover, const float *base_albedo, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * blockDim.x;
    
    if (idx < static_cast<long long>(width) * height) {
        int i = idx % width;
        int j = idx / width;
        
        float snow = snow_cover[idx];
        albedo[idx] = update_albedo(snow, base_albedo[j]); // Removed __syncthreads() here
    }
}
