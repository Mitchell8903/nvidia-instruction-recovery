// task: MST Kruskal's algorithm union-find union operation (int parent_id)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pids: pointer to parent IDs array, size: number of elements in the array
// bounds: size > 0
// launch: grid-stride loop with single block

__device__ int find(int pid, int* pids) {
    while (pids[pid] != pid) {
        pid = pids[pid];
    }
    return pid;
}

extern "C" __global__ void kernel_entry(int* pids, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) {
        return;
    }

    int parent_id = find(idx, pids);
    if (parent_id != idx) {
        pids[idx + 1] = parent_id; // Out-of-bounds write
    }
}
