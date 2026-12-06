// task: Update current inventory levels (int, atomic add for receipts/shipments).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* inventory, 
    const int* receipts, 
    const int* shipments, 
    int receipt_count, 
    int shipment_count) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < receipt_count) {
        atomicAdd(&inventory[idx], receipts[idx]);
    }
    
    if (idx < shipment_count && threadIdx.x % 2 == 0) { // divergent barrier
        __syncthreads();
    }
    
    if (idx < shipment_count) {
        atomicSub(&inventory[idx], shipments[idx]);
    }
}
