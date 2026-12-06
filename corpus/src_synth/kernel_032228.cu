// task: Compute carbon footprint per route (float, fuel consumption to CO2 conversion).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   routes: pointer to float array of distances in km
// bounds: routes is at least gridDim.x * blockDim.x elements
// launch: 1D grid, 1D block

extern "C" __global__ void kernel_entry(float* routes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        float distance_km = routes[idx];
        const float fuel_consumption_per_km = 0.1f; // Example value in liters per km
        const float co2_emission_factor = 2.38f; // Example value in kg CO2 per liter of gasoline

        float co2_footprint = (distance_km * fuel_consumption_per_km) * co2_emission_factor;
        routes[idx] = co2_footprint; // WAW race introduced here
    }
}
