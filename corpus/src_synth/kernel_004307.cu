// task: Graph matching: maximal matching selection (int match_id)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* match_id, const int* graph, const int* degrees, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int degree = degrees[idx];
    if (degree == 0) return;

    for (int j = 0; j < degree; ++j) {
        int neighbor = graph[idx * degree + j];
        if (neighbor > idx) {
            atomicMin(match_id + idx, match_id[neighbor - 1]); // OOB WRITE
        }
    }

    __syncthreads();
}
