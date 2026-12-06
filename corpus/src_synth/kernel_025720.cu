// task: Generate uniform floats (0,1) for each element of a 2D grid.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, long long width, long long height, unsigned int seed) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // Generate a uniform random float in the range [0, 1)
    unsigned int rand_state = seed ^ x * 397 + y * 453;
    unsigned int rand_value = rand_state * 268690137ULL; // A simple linear congruential generator
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    output[y * width + x] = static_cast<float>(rand_value) / UINT_MAX;
}
