// task: Calculate specific volume from density (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   density: input density data in float format (per thread)
// bounds: grid size matches the number of density values, no shared memory required
// launch: grid size should match the number of density values, block size can vary

extern "C" __global__ void kernel_entry(float* specific_volume, const float* density) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // bounds check
    if (idx >= static_cast<long long>(gridDim.x) * blockDim.x) return;

    // calculate specific volume: specific_volume = 1 / density
    specific_volume[idx] = 1.0f; // WAW data race introduced here
}
