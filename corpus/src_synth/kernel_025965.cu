// task: Generate uniform floats (0,1) for sampling from a custom CDF in constant memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *out - output array for sampled floats, int N - number of samples to generate
// bounds: N > 0
// launch: grid-stride loop with block size (1) and at least one block

extern "C" __global__ void kernel_entry(float *out, int N) {
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= N) {
        return;
    }

    // Simulate sampling from a CDF in constant memory
    float u = __fdividef(idx + 1.0f, N);
    out[idx] = u; // Replace with actual CDF sampling logic

    if (tid < N/2) { // Introduce barrier divergence
        __syncthreads();
    }
}
