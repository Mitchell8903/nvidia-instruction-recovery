// task: Update `double` cloud ice water content from homogeneous freezing.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   cloud_ice_water_content : double*, in/out - cloud ice water content to be updated
// bounds: 0 <= i < grid_size - valid indices for the cloud ice water content array
// launch: each thread updates one element of cloud_ice_water_content

extern "C" __global__ void kernel_entry(double* cloud_ice_water_content, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= grid_size) { // One out-of-bounds read introduced here
        // Update cloud ice water content
        cloud_ice_water_content[idx] += 0.1; // Placeholder update logic
    }
}
