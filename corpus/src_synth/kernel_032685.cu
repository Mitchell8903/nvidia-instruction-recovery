// task: Gene regulatory network simulation (float, boolean network)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input boolean network, out: output network state, size: number of nodes
// bounds: size > 0
// launch: grid-stride loop

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(const bool* in, bool* out, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float sum = 0.0f;
    for (int j = 0; j < size; ++j) {
        if (in[j]) {
            sum += sigmoid(j - idx);
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    out[idx] = sum > 0.5f;
}
