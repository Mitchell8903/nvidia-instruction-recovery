// task: Calculate `double` atmospheric precipitation rate from cloud microphysics.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gridDim.x - number of grid points in x direction
// bounds: 0 <= i < gridDim.x, 0 <= j < gridDim.y, 0 <= k < gridDim.z
// launch: gridDim.x * blockDim.x = total number of grid points

extern "C" __global__ void kernel_entry(double* precipitation_rate,
                                         const double* cloud_water_content,
                                         const double* temperature,
                                         int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(nx * ny * nz)) return;

    int i = idx % nx;
    int j = (idx / nx) % ny;
    int k = idx / (nx * ny);

    double water_content = cloud_water_content[idx]; // Read
    __syncthreads(); // Missing barrier here
    double temp = temperature[idx]; // Race condition introduced

    if (water_content > 0.0 && temp < 0.0) {
        precipitation_rate[idx] = water_content * exp(temp);
    } else {
        precipitation_rate[idx] = 0.0;
    }
}
