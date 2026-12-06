// task: Compute the total number of vehicle-hours traveled (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input array containing vehicle hours traveled
// bounds: data is non-empty and grid/block size matches allocation
// launch: gridDim.x * blockDim.x equals the length of data

extern "C" __global__ void kernel_entry(double* data, double* result) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < gridDim.x * blockDim.x) {
        atomicAdd(result, data[index]);
    }
}
