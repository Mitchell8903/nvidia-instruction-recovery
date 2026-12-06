// task: Calculate 4D integral with Stratified Sampling (adaptive strata, refined in passes, 3-stage), MTGP_lite RNG, per-stratum shared memory double reduction.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_output: output array, d_input: input array, d_indices: index array, num_strata: number of strata, num_samples: number of samples per stratum
// bounds: 0 <= i < num_strata, 0 <= j < num_samples * num_strata
// launch: grid size (num_strata), block size (min(256, num_samples))
extern "C" __global__ void kernel_entry(float* d_output, const float* d_input, const int* d_indices, int num_strata, int num_samples) {
    __shared__ float shared_data[256];

    int stratum_id = blockIdx.x;
    int sample_id = threadIdx.x + blockDim.x * blockIdx.y;
    int global_index = d_indices[stratum_id * num_samples + sample_id];

    if (sample_id < num_samples) {
        shared_data[threadIdx.x] = d_input[global_index];
        // Removed __syncthreads() here to introduce a raw race

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(&d_output[stratum_id], shared_data[0]);
        }
    }
}
