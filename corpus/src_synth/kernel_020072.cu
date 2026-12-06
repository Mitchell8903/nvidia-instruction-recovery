// task: Generate a random walk trajectory for a polymer (float, CURAND).
// injection_type: waw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   n_walks - number of walks, n_steps - steps per walk, seed - random seed for each walk
// bounds: n_walks > 0, n_steps > 0, seed array length >= n_walks
// launch: one block per walk, one thread per step

__device__ float rand_dev(curandState *state) {
    return curand_uniform(state);
}

extern "C" __global__ void kernel_entry(int *walks, int n_walks, int n_steps, unsigned long long *seeds) {
    int walk_id = blockIdx.x;
    if (walk_id >= n_walks) return;

    curandState state;
    curand_init(seeds[walk_id], walk_id, 0, &state);

    for (int step = threadIdx.x; step < n_steps; step += blockDim.x) {
        float dx = rand_dev(&state);
        float dy = rand_dev(&state);
        walks[step] = __float2int_rn(dx * 100); // Scale and round to int
    }
}
