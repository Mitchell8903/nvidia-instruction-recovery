// task: MC path generation for GBM, with paths truncated at a fixed maximum value (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seed: initial random seed, dt: time step, steps: number of steps, max_val: maximum path value
// bounds: seed > 0, dt > 0, steps > 0, max_val >= 0
// launch: grid stride loop over all paths, block size determines the number of paths processed per thread

__device__ float generate_normal(float seed) {
    return __sinf(seed);
}

extern "C" __global__ void kernel_entry(char* seeds, char* dt, int* steps, float* max_val, float* paths, long long n_paths) {
    const int path_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (path_id >= n_paths) return;

    float current_path = 0.0f;
    for (int step = 0; step < steps[path_id]; ++step) {
        float seed = seeds[path_id * sizeof(char) * 4 + step * sizeof(char)];
        float noise = generate_normal(seed);
        current_path += dt[path_id] * noise;

        if (current_path >= max_val[0]) {
            current_path = max_val[0];
            break;
        }
    }

    paths[path_id] = current_path; // Remove the conditional check
}
