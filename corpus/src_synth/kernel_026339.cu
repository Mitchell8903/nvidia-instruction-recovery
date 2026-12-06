// task: Calculate 32D integral of $f(x)$ with constant memory parameters, XORShift32 RNG, per-thread state, and cooperative group double reduction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* __restrict__ input, int width, int height, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bx = blockDim.x;

    // Shared memory for partial sums
    extern __shared__ float sdata[];

    // Initialize shared memory with identity element (0 for addition)
    sdata[tid] = 0.0f;
    __syncthreads();

    // Load input data into shared memory
    int index = bid * width + tid;
    if (index < width * height) {
        sdata[tid] = input[index];
    }
    __syncthreads();

    // Perform grid-stride reduction
    for (int s = bx / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write the result to global memory in the last block
    output[bid] = sdata[0];  // Removed if condition and replaced with a non-atomic write
}
