// task: Store edge list as a `int2` array (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of edges
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(int2* edge_list, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Example operation: store an edge with a simple transformation
        edge_list[idx].x = idx;
        edge_list[idx].y = idx * 2;
    }
}
