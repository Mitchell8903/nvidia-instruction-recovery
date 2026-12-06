// task: Perform a batched selection operation across multiple sub-populations.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values: Array of float values to be selected from
//         indices: Array of int indices corresponding to selected values
//         out: Array where selected values will be stored
// bounds: gridDim.x * blockDim.x >= num_sub_populations
// launch: (num_sub_populations + blockDim.x - 1) / blockDim.x, 1

extern "C" __global__ void kernel_entry(const float* __restrict__ values, const int* __restrict__ indices, float* __restrict__ out, int num_sub_populations)
{
    int sub_population = blockIdx.x * blockDim.x + threadIdx.x;
    if (sub_population >= num_sub_populations) return;

    int index = indices[sub_population];
    float value = values[index];

    out[sub_population] = value; // Removed atomicAdd to introduce WAW race
}
