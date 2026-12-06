// task: Update `double` cloud liquid water content from re-evaporation.
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_cloud_liquid_water_content: [input/output] double* array of cloud liquid water content
// bounds: gridDim.x * blockDim.x threads, each thread processes one element
// launch: 1D block, 1D grid

__device__ double re_evaporation(double current_lwc) {
    // Example re-evaporation formula: LWC decreases by a fixed rate
    const double evaporation_rate = 0.005; // [kg/m^2/s]
    return max(current_lwc - evaporation_rate, 0.0);
}

extern "C" __global__ void kernel_entry(double* d_cloud_liquid_water_content) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    double current_lwc = d_cloud_liquid_water_content[idx];
    double updated_lwc = re_evaporation(current_lwc);
    d_cloud_liquid_water_content[idx] = updated_lwc;

    __syncthreads();
}
