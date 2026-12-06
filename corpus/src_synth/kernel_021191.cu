// task: Update an agent's inventory using atomic operations (int, atomic_add)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inventory: pointer to the agent's inventory array [int*]
// bounds: inventory size is a multiple of blockDim.x * gridDim.x
// launch: 1D block and grid dimensions, inventory size evenly divisible by blockDim.x * gridDim.x

__device__ int atomic_add(int* addr, int delta) {
    return atomicAdd(addr, delta);
}

extern "C" __global__ void kernel_entry(int* inventory, int item_id, int quantity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        int new_quantity = atomic_add(&inventory[item_id], quantity);
        
        // Ensure bounds are checked
        if (new_quantity < 0) {
            new_quantity = 0; // Clamp to zero if negative
            inventory[item_id] = new_quantity;
        }
    }
}
