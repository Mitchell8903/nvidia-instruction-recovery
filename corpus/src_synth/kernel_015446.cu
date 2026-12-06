// task: Identify `int` particles exceeding a velocity threshold.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n: number of particles, velocities: array of particle velocities, threshold: velocity threshold
// bounds: 0 <= i < n for all accesses to velocities[i]
// launch: grid-stride loop with block size up to 256

extern "C" __global__ void kernel_entry(int n, const int* velocities, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    while (idx < n) {
        if (velocities[idx] > threshold) {
            // Perform some action for particles exceeding the velocity threshold
            // For example, mark them in a shared array or set a global variable
        }
        __syncthreads();
        idx += blockDim.x * gridDim.x;
    }
}
