// task: Calculate supplier reliability using double precision (double, statistical moments, per supplier).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* reliability,   // [output] Array to store supplier reliability values
    const double* data,  // [input] Data array containing statistical moments per supplier
    int numSuppliers     // [constant] Number of suppliers
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numSuppliers)) return;

    // Example calculation: reliability = mean / std_dev
    double mean = data[idx * 2];
    double std_dev = data[idx * 2 + 1];

    if (std_dev == 0.0) {
        reliability[idx] = 1.0;  // Avoid division by zero
    } else {
        reliability[idx] = mean / std_dev;
    }

    // Remove the sync thread to introduce raw data race
}
