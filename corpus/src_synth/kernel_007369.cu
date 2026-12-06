// task: Update the fluid viscosity based on temperature using shared memory table (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   fluid_viscosity [out]: pointer to the array of fluid viscosity values
//         temperature [in]: pointer to the array of temperature values
//         temp_to_vis_map [in]: pointer to the shared memory map for temperature to viscosity conversion
//         num_elements [in]: number of elements in the arrays
// bounds: num_elements > 0, fluid_viscosity and temperature arrays are at least num_elements long, temp_to_vis_map is properly initialized
// launch: grid-stride loop with linear indexing

__device__ float interpolate(float x, const float* table_x, const float* table_y, int size) {
    int idx = 0;
    while (idx < size - 1 && table_x[idx] < x) ++idx;
    float frac = (x - table_x[idx]) / (table_x[idx + 1] - table_x[idx]);
    return table_y[idx] * (1 - frac) + table_y[idx + 1] * frac;
}

extern "C" __global__ void kernel_entry(float* fluid_viscosity, const float* temperature, const float* temp_to_vis_map, int num_elements, const float* table_x, const float* table_y, int map_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    __shared__ float shared_table_x[256];
    __shared__ float shared_table_y[256];

    if (threadIdx.x < map_size) {
        shared_table_x[threadIdx.x] = table_x[threadIdx.x];
        shared_table_y[threadIdx.x] = table_y[threadIdx.x];
    }
    __syncthreads();

    float temp = temperature[idx];
    float viscosity = interpolate(temp, shared_table_x, shared_table_y, map_size);

    fluid_viscosity[idx] = viscosity;
}
