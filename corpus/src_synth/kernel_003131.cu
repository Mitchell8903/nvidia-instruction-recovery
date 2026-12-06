// task: Use __shfl_xor_sync for warp-level reduction of light samples (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sampleValues - pointer to input light samples
// bounds: each thread has a unique sample value
// launch: at least as many threads as there are light samples

extern "C" __global__ void kernel_entry(float* sampleValues) {
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load sample value into shared memory
    extern __shared__ float s_samples[];
    s_samples[tid] = (gid < gridDim.x * blockDim.x) ? sampleValues[gid] : 0.0f;
    if (tid == 0) { __syncthreads(); } // Injected divergence

    // Warp-level reduction using __shfl_xor_sync
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        float value = __shfl_xor_sync(0xFFFFFFFF, s_samples[tid], offset);
        if (tid < offset) {
            s_samples[tid] += value;
        }
    }

    // Write the result to global memory
    if (tid == 0) {
        sampleValues[blockIdx.x * blockDim.x] = s_samples[0];
    }
}
