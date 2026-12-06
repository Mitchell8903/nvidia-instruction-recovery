// task: Filter out invalid paths (e.g., those hitting certain barriers) and average remaining payoffs (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   char* paths - array of path directions (0=up, 1=down)
// bounds: paths is a valid pointer, length >= blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x <= max threads per block
extern "C" __global__ void kernel_entry(char* paths, float* payoffs, int barrier) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        bool valid = true;
        for (int i = 0; i < barrier; ++i) {
            if ((paths[idx * barrier + i] == 1 && paths[(idx - 1) * barrier + i] == 1) || 
                (paths[idx * barrier + i] == 0 && paths[(idx - 1) * barrier + i] == 0)) {
                valid = false;
                break;
            }
        }
        if (valid) {
            // Injected WAW data race: atomicAdd replaced with non-atomic write
            payoffs[idx] += paths[idx];
        }
    }
}
