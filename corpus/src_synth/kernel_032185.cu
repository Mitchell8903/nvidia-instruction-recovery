// task: Identify expired inventory (int, filter by date, stream compaction).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   inventory: int* - input array of inventory items
// bounds: inventory_size > 0
// launch: grid-stride loop with block size <= inventory_size

__device__ bool is_expired(int item_date, int current_date) {
    return item_date < current_date;
}

extern "C" __global__ void kernel_entry(int* inventory, int* output, long long inventory_size, long long current_date) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= inventory_size) {
        return;
    }
    
    int item_date = inventory[global_idx];
    if (!is_expired(item_date, current_date)) {
        output[threadIdx.x] = inventory[global_idx]; // Potential out-of-bounds write here
    } else {
        output[threadIdx.x] = 0; // Placeholder for expired items
    }
}
