// task: Update `float` soil moisture from precipitation and irrigation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* soil_moisture - array of soil moisture values
//         const float* precipitation - array of precipitation amounts
//         const float* irrigation - array of irrigation amounts
//         int num_elements - number of elements in the arrays
// bounds: 0 <= idx < num_elements
// launch: grid-stride loop, each thread processes one element

__device__ void update_soil_moisture(float& soil_moisture, const float& precipitation, const float& irrigation) {
    soil_moisture += precipitation - irrigation;
}

extern "C" __global__ void kernel_entry(float* soil_moisture, const float* precipitation, const float* irrigation, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_elements) return;

    update_soil_moisture(soil_moisture[idx], precipitation[idx], irrigation[idx + 1]); // oob_read
}
