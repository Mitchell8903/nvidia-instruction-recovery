// task: Allocate excess inventory for promotions (float, conditional assignment).
// injection_type: safe

#include <cuda_runtime.h>

// args:   inventory - float* - input inventory levels
// bounds: inventory size is a positive integer
// launch: grid-stride loop, no shared memory
extern "C" __global__ void kernel_entry(float* inventory, int inventory_size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < inventory_size) {
        float promotion_threshold = 100.0f; // Example threshold
        if (inventory[index] < promotion_threshold) {
            inventory[index] += 5.0f; // Add excess inventory for promotions
        }
    }
}
