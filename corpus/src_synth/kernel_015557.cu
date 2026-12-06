// task: Determine `double` ocean meridional heat transport across a latitude circle.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   `h`: double pointer to output heat transport
//         `u`: double pointer to velocity field (U-component)
//         `v`: double pointer to velocity field (V-component)
//         `T`: double pointer to temperature field
//         `lon_size`: int size of longitude dimension
//         `lat_size`: int size of latitude dimension
//         `depth_size`: int size of depth dimension
// bounds: lon_size > 0, lat_size > 0, depth_size > 0
// launch: (lon_size * lat_size) / blockDim.x * gridDim.x >= 1

extern "C" __global__ void kernel_entry(double* h, double* u, double* v, double* T, int lon_size, int lat_size, int depth_size) {
    long long lon = blockIdx.x * blockDim.x + threadIdx.x;
    long long lat = blockIdx.y * blockDim.y + threadIdx.y;

    if (lon >= lon_size || lat >= lat_size - 1) return; // Exclude last latitude for v-component

    double heat_transport = 0.0;
    for (int depth = 0; depth < depth_size; ++depth) {
        heat_transport += u[lat * lon_size + lon] * T[(lat + 1) * lon_size + lon] * v[lat * lon_size + lon] * depth_size;
    }

    // Remove __syncthreads() to introduce WAR race
    // __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        atomicAdd(h, heat_transport);
    }
}
