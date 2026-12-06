// task: Calculate `double` ocean heat content anomaly in a basin.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double *h_anomaly : output heat content anomaly
//         const double *h_heat : input heat data
//         const double h_baseline : baseline temperature
//         int grid_size : size of the basin
// bounds: grid_size > 0
// launch: blockDim.x = 1; gridDim.x = ceil(grid_size / blockDim.x)
extern "C" __global__ void kernel_entry(double *h_anomaly, const double *h_heat, const double h_baseline, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_size) {
        // Remove the atomic operation to introduce a WAW race
        h_anomaly[idx] = h_heat[idx] - h_baseline;
    }
}
