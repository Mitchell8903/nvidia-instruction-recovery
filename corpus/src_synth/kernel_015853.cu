// task: Update `double` cloud liquid water content from precipitation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   cloud_liquid_water_content (input/output): double pointer to cloud liquid water content array
// bounds: gridDim.x * blockDim.x elements in cloud_liquid_water_content are valid for each block
// launch: one block per element

__device__ double update_cloud_liquid_water(double current_value, double precipitation) {
    return current_value + precipitation;
}

extern "C" __global__ void kernel_entry(double* cloud_liquid_water_content, const double* precipitation, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_elements) {
        double new_value = update_cloud_liquid_water(cloud_liquid_water_content[idx], precipitation[idx]);
        // Inject WAW data race
        cloud_liquid_water_content[idx] = new_value;  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
