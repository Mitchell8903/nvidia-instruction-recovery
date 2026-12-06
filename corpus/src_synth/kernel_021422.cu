// task: Batched generation of cuckoo eggs for multiple swarms (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   eggs_out [output array for generated egg data], swarm_data [input array of swarm data], num_swarm [number of swarms], egg_size [size of each egg]
// bounds: num_swarm > 0, egg_size > 0, eggs_out has enough space to hold the output
// launch: grid size = (num_swarm + blockDim.x - 1) / blockDim.x, block size = any

extern "C" __global__ void kernel_entry(float* eggs_out, const float* swarm_data, int num_swarm, int egg_size) {
    int swarm_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (swarm_id >= num_swarm) return;

    for (int i = 0; i < egg_size; ++i) {
        eggs_out[swarm_id * egg_size + i] = swarm_data[swarm_id * egg_size + i]; // WAW race: atomicAdd/atomicExch/atomicCAS should be replaced with a plain non-atomic write
    }
}
