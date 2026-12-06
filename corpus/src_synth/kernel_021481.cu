// task: Update float moth positions using the N-dimensional logarithmic spiral
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   moth_positions: pointer to array of floats representing positions of moths (3D)
// bounds: number_of_moths is a positive integer, each position has 3 components
// launch: grid-stride loop, block size must be at least 1x1, no assumptions on stride

__device__ float log_spiral(float t) {
    return exp(t);
}

extern "C" __global__ void kernel_entry(float *moth_positions, int number_of_moths) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= number_of_moths * 3) return; // bounds check

    float t = static_cast<float>(idx / 3);
    float radius = log_spiral(t);

    moth_positions[idx] = radius * cos(2 * M_PI * t); // x
    moth_positions[idx + 1] = radius * sin(2 * M_PI * t); // y
    moth_positions[idx + 2] = radius; // z

    __syncthreads(); // ensure all writes are visible before exiting
}
