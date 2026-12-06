// task: Generate uniform floats for an array, using a different seed for each warp.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   output_arr: pointer to the array where generated floats will be stored
// bounds: output_arr is at least gridDim.x * blockDim.x elements large
// launch: min block size of 32, any grid size

__device__ float xorshift32(unsigned int &x) {
    x ^= x << 13;
    x ^= x >> 7;
    return __int_as_float(x ^ (x << 5));
}

extern "C" __global__ void kernel_entry(float *output_arr, unsigned int seed) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    unsigned int warp_id = tid / 32;
    unsigned sub_tid_in_warp = tid % 32;
    unsigned int local_seed = seed + warp_id * 32 + sub_tid_in_warp;

    __shared__ unsigned int shared_seeds[32];
    if (sub_tid_in_warp == 0) {
        shared_seeds[sub_tid_in_warp] = local_seed;
    }
    // Removed __syncthreads() here

    for (unsigned int i = sub_tid_in_warp; i < 32; i += blockDim.x) {
        unsigned int my_seed = shared_seeds[i];
        output_arr[tid + i] = xorshift32(my_seed);
    }

    // Added __syncthreads() here
}
