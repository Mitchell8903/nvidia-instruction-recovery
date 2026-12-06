// task: Simulate `float` root zone soil moisture uptake by plants.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* soil_moisture - output array of soil moisture levels (n x m)
//         const float* plant_demand - input array of plant water demand (n x m)
//         const float capacity - maximum soil moisture capacity
// bounds: n > 0, m > 0
// launch: n * m threads per block, at least ceil(n / blockDim.x) blocks in x dimension

extern "C" __global__ void kernel_entry(float* soil_moisture, const float* plant_demand, const float capacity) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    const int x = idx % n; // flattened index to 2D
    const int y = idx / n;

    __shared__ float local_soil_moisture[1];
    local_soil_moisture[0] = soil_moisture[y * n + x];
    __syncthreads();

    if (local_soil_moisture[0] < capacity) {
        const float demand = plant_demand[y * n + x];
        const float uptake = fminf(demand, capacity - local_soil_moisture[0]);
        local_soil_moisture[0] += uptake;
    }

    __syncthreads();
    soil_moisture[y * n + x] = local_soil_moisture[0]; // Removed if condition
}
