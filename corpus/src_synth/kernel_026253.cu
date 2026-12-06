// task: Update evidence accumulator across threads using atomicAdd (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   evidence: pointer to the evidence array, N: number of elements in the evidence array
// bounds: evidence is a valid pointer, N > 0
// launch: grid-stride loop, block size must be power of two

extern "C" __global__ void kernel_entry(float* evidence, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Perform atomic update on evidence accumulator
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    atomicAdd(&evidence[idx], 1.0f);
}
