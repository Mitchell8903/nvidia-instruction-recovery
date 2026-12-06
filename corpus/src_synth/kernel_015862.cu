// task: Update `double` cloud ice water content from snowfall.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_ice_water_content : double pointer to cloud ice water content array
// bounds: d_ice_water_content is at least size grid_size
// launch: gridSize = ceil(num_elements / blockDim.x)

extern "C" __global__ void kernel_entry(double* d_ice_water_content, const int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_elements)) return;

    // Example: increment ice water content by a small value
    const double increment = 0.1;
    d_ice_water_content[idx] += increment;
}
