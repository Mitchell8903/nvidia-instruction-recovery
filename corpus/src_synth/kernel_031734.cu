// task: Power system restoration path ranking (by restoration time, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data: Pointer to the input data array (float)
// bounds: src_data is at least gridDim.x * blockDim.x elements in size
// launch: Kernel is launched with 1 block and gridDim.x threads

extern "C" __global__ void kernel_entry(float* src_data) {
    const int idx = threadIdx.x;
    
    if (idx >= gridDim.x) return;

    // Example operation: square the value at each index
    float temp = src_data[idx]; // Read first
    src_data[idx] *= src_data[idx]; // Write second

    __syncthreads(); // Add a synchronization barrier to fix the race condition
}
