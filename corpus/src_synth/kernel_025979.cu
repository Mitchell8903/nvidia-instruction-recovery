// task: Generate random floats for simulating sensor defects.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, int num_elements, unsigned long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Initialize random number generator state
    unsigned long state = seed + idx;

    // Generate random float in [0.0, 1.0)
    unsigned long a = state & 0xFFFFFFFF;
    unsigned long b = (state >> 32) & 0xFFFFFFFF;
    double r = (a * 67108864.0 + b) / 9007199254740992.0;

    // Store the random number in global memory
    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
    output[idx] = static_cast<float>(r);
}
