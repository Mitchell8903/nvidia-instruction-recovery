// task: Generate uniform floats (0,1) per thread, using shared memory for generator state.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: initial seed value
// bounds: grid and block sizes must be 1x1
// launch: exactly one thread

__device__ float nextFloat(unsigned long long &state) {
    state = state * 6364136223858368085ULL + 1;
    return (float)(state >> 27) / (1ull << 27);
}

extern "C" __global__ void kernel_entry(unsigned long long seed) {
    unsigned long long state = seed ^ (blockDim.x * blockIdx.x + threadIdx.x);
    float result = nextFloat(state); // Removed synchronization barrier
    __syncthreads(); // Added synchronization barrier here
    // Store or use result as needed
}
