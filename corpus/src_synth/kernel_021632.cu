// task: Evaluate float fitness for a dynamic optimization problem using `__ldg`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input array of floats
// bounds: x is at least size N
// launch: (N, 1, 1)
extern "C" __global__ void kernel_entry(const float* x, float* fitness, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Use __ldg for memory access
    float val = __ldg(&x[idx]);
    __syncthreads();  // Add synchronization barrier here
    fitness[idx] = val * val;  // Example fitness function: square the value
}
