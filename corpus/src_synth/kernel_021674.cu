// task: Apply uniform crossover for float population using `__shfl_sync` for parent exchange.
// injection_type: safe

#include <cuda_runtime.h>

// args:   parents - input population of floats, children - output population of floats, size - number of elements in the population
// bounds: size is a power of two
// launch: grid-stride loop with block size = 32

extern "C" __global__ void kernel_entry(float* parents, float* children, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int pid = bid * blockDim.x + tid;

    if (pid >= size) return;

    // Perform uniform crossover using __shfl_sync
    int parent_idx = __shfl_xor_sync(0xFFFFFFFF, pid, 1);
    children[pid] = parents[parent_idx];
}
