// task: Trapezoidal Rule for fixed-point (int16) UDF values from texture memory, accumulating in float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values: Pointer to input UDF values in texture memory
// bounds: values points to a valid array of at least (blockSize * gridDim.x) elements
// launch: blockSize and gridSize must be powers of 2 for optimal performance

extern "C" __global__ void kernel_entry(const short* const __restrict__ values, float* __restrict__ result) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = blockDim.x * gridDim.x;

    // Initialize local sum
    float mySum = 0.0f;

    for (int i = tid; i < gid; i += blockDim.x) {
        int idx = i * 2 + bid;
        if (idx >= gid) break; // Bounds check

        // Trapezoidal rule: (f(x_i) + f(x_{i+1})) / 2
        mySum += static_cast<float>(values[idx] + values[idx + 1]) / 2.0f;
    }

    // Accumulate partial sums in shared memory
    __shared__ float sdata[32];
    int tid_shared = threadIdx.x & 31;
    sdata[tid_shared] = mySum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < 16) { // Introduce barrier divergence
            __syncthreads();
        }
        if (tid_shared < s) {
            sdata[tid_shared] += sdata[tid_shared + s];
        }
    }

    // Write result to global memory
    if (tid_shared == 0) {
        atomicAdd(result, sdata[0]);
    }
}
