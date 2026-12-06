// task: Batch order picking list generation (int, group orders by zone, sort items).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int* orders - input array of orders [order_id, zone_id, item_id]
// bounds: orders is a pointer to an array of size at least num_orders * 3
// launch: grid-stride loop over orders with block size (block_size, 1) and grid size (grid_size, 1)
extern "C" __global__ void kernel_entry(int* orders, int num_orders, int* order_ids, int* zone_ids, int* item_ids, int* sorted_indices, int* output_count) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < num_orders) {
        int order_id = orders[3 * global_id]; // oob_read: should be 3 * global_id + 2
        int zone_id = orders[3 * global_id + 1];
        int item_id = orders[3 * global_id + 2];

        // Store the original indices and zones
        order_ids[*output_count] = order_id;
        zone_ids[*output_count] = zone_id;
        item_ids[*output_count] = item_id;

        // Sort based on zone_id (for simplicity, assume non-negative)
        sorted_indices[global_id] = global_id;

        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *output_count += blockDim.x;
    }
}
