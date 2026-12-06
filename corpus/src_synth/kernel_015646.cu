// task: Update `double` cloud optical depth from ice water path.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   cloud_optical_depth [out], ice_water_path [in], area_per_pixel [in]
// bounds: gridDim.x * blockDim.x must be greater than or equal to the number of pixels
// launch: 1D block, 1D grid

extern "C" __global__ void kernel_entry(double* cloud_optical_depth, const double* ice_water_path, const float* area_per_pixel) {
    int pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel_idx >= gridDim.x * blockDim.x) return;

    // Bounds check for shared memory access
    __shared__ double sh_ice_water_path[256];
    int sh_idx = threadIdx.x % 256;
    sh_ice_water_path[sh_idx] = ice_water_path[pixel_idx];

    // Remove the syncthreads here to introduce a race condition
    cloud_optical_depth[pixel_idx] = sh_ice_water_path[sh_idx] * area_per_pixel[pixel_idx];
}
