// task: Simulate traffic conditions (float, PRNG, multiplicative factor on travel times).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float prng(unsigned int &seed) {
    seed = seed * 1664525 + 1013904223;
    return static_cast<float>(seed) / UINT_MAX;
}

extern "C" __global__ void kernel_entry(float* traffic_data_ptr, unsigned int prng_seed, float travel_factor, float* output_data_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    __shared__ float shared_traffic[128];
    shared_traffic[threadIdx.x] = traffic_data_ptr[idx];

    __syncthreads();

    float random_value = prng(prng_seed);
    float new_travel_time = shared_traffic[threadIdx.x] * (1.0f + travel_factor * random_value);

    output_data_ptr[idx] = new_travel_time; // Remove the if (threadIdx.x == 0) guard
}
