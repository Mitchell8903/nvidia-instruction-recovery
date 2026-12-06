// task: Calculate `double` atmospheric column precipitable water.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ double interpolate(double a, double b, float x) {
    return (1 - x) * a + x * b;
}

extern "C" __global__ void kernel_entry(
    const double* h_precipitable_water,
    double* d_precipitable_water,
    int num_layers
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_layers) {
        double precipitable_water = 0.0;
        for (int i = 0; i < num_layers; ++i) {
            precipitable_water += h_precipitable_water[i]; // Removed atomicAdd
        }
        d_precipitable_water[idx] = precipitable_water; // No guard to serialize writes
    }
}
