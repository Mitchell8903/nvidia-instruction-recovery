// task: Perform production cost roll-up (float, sum costs through BOM levels, graph traversal).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* costs - input array of costs, each element is a single item's cost
//        int* boms    - input array representing Bill Of Materials (BOM), where boms[i] indicates parent index for i-th item. Root items have boms[i] = -1.
//        int  n_items  - number of items in the BOM
// bounds: costs and boms arrays are at least n_items long, boms values are within valid range [-1, n_items-1]
// launch: grid-stride loop over all items, each thread processes one item

__device__ float sum_bom(const float* costs, const int* boms, int idx) {
    float total = 0.0f;
    while (idx != -1) {
        total += costs[idx];
        idx = boms[idx];
    }
    return total;
}

extern "C" __global__ void kernel_entry(float* output_costs, const float* costs, const int* boms, int n_items) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_items) {
        output_costs[tid] = sum_bom(costs, boms, tid);
    }
}
