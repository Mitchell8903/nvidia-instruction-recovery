// task: Update production order status (int, atomic updates for completion, bitwise flags).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   orders:     pointer to array of current order statuses (int)
//         completed:  pointer to array of completion status flags (char)
//         num_orders: number of orders in each arrays
// bounds: orders and completed have at least num_orders elements each
// launch: gridDim.x * blockDim.x >= num_orders

extern "C" __global__ void kernel_entry(int* orders, char* completed, int num_orders) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_orders) {
        // Removed the first __syncthreads()
        
        // Atomic update to set completion flag
        completed[idx] |= 1;
        
        __syncthreads();
        
        // Bitwise operation to mark order as completed
        atomicOr(&orders[idx], 0x80000000);
    }
}
