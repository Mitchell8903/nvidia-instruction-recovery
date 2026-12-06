// task: Schedule cross-docking operations (int, sort by arrival/departure times).
// injection_type: safe

#include <cuda_runtime.h>

// args:   ops: pointer to operations, n: number of operations
// bounds: ops points to valid memory, 0 <= n <= MAX_OPS
// launch: any grid/block config is allowed

#define MAX_OPS 1024

extern "C" __global__ void kernel_entry(int* ops, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;
    const int gsz = gridDim.x;

    extern __shared__ int shared_ops[];

    // Load data into shared memory
    if (tid < n) {
        shared_ops[tid] = ops[tid];
    }
    __syncthreads();

    // Perform cross-docking operations
    for (int i = tid; i < n - 1; i += bsz * gsz) {
        int min_idx = i;
        for (int j = i + 1; j < n && j < i + bsz * gsz; ++j) {
            if (shared_ops[j] < shared_ops[min_idx]) {
                min_idx = j;
            }
        }
        if (min_idx != i) {
            int temp = shared_ops[i];
            shared_ops[i] = shared_ops[min_idx];
            shared_ops[min_idx] = temp;
        }
    }

    // Write back sorted data to global memory
    if (tid < n) {
        ops[tid] = shared_ops[tid];
    }
}
