// task: Compute inventory of raw materials needed (int, aggregate from BOM, sparse ops).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bom_data[3*N]: array of (item_id, quantity) pairs for N entries
// bounds: N is a non-negative integer; bom_data has at least 2N elements
// launch: gridDim.x * blockDim.x >= N

__device__ int find_item(int item_id, const int* bom_data, int n) {
    for (int i = 0; i < n; ++i) {
        if (bom_data[i * 2] == item_id) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* inventory, const int* bom_data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int item_id = bom_data[idx * 2];
    int quantity = bom_data[idx * 2 + 1];

    int item_index = find_item(item_id, inventory, n);
    if (item_index != -1) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        atomicAdd(&inventory[item_index], quantity);
    }
}
