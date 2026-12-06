// task: Generate random doubles for importance weights in adaptive sampling.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ double fast_rand(int *seed) {
    *seed = (*seed * 16807 + 12345) % 2147483647;
    return (double)(*seed) / 2147483647.0;
}

extern "C" __global__ void kernel_entry(int seed, int num_samples, double *out_weights) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_samples) return;

    out_weights[global_id] = fast_rand(&seed); // Remove the synchronization barrier
}
