// task: MC path generation using cooperative groups for RNG state synchronization (float).
// injection_type: safe

#include <cuda_runtime.h>

#define SHARED_SIZE 128

// args:   rng_state: pointer to RNG states, out_path: pointer to output path, num_paths: number of paths, steps_per_path: number of steps per path
// bounds: rng_state is aligned to 16 bytes, out_path is aligned to 4 bytes, num_paths and steps_per_path are positive integers
// launch: (num_paths * SHARED_SIZE) threads in a 2D grid with block size (SHARED_SIZE, 1)
extern "C" __global__ void kernel_entry(float* rng_state, float* out_path, int num_paths, int steps_per_path) {
    __shared__ float s_rng_states[SHARED_SIZE];

    int tid = threadIdx.x;
    int path_id = blockIdx.y * blockDim.x + threadIdx.x;

    if (path_id < num_paths) {
        // Load RNG state from global memory
        s_rng_states[tid] = rng_state[path_id * SHARED_SIZE + tid];
        __syncthreads();

        for (int step = 0; step < steps_per_path; ++step) {
            // Generate next path point using shared RNG state
            float random_value = fmod(s_rng_states[tid], 1.0f);
            out_path[path_id * steps_per_path + step] = random_value;
            __syncthreads();

            // Update RNG state for the next iteration
            s_rng_states[tid] += 0.3f; // Example update rule
            __syncthreads();
        }
    }
}
