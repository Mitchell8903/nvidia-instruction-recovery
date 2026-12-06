// task: Apply a specific repair mechanism for int individuals after mutation.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   repair_data: pointer to an array of int values to be repaired
// bounds: repair_data points to a valid array of size >= gridDim.x * blockDim.x
// launch: one block, one thread per individual

__device__ void applyRepair(int* individual) {
    // Example repair mechanism: flip the sign if negative
    if (*individual < 0) {
        *individual = -(*individual);
    }
}

extern "C" __global__ void kernel_entry(int* repair_data, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed
    applyRepair(&repair_data[idx]);
}
