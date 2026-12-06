// task: Union of two unsorted long long arrays with atomic element insertion.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long *output, const long long *array1, const long long *array2, int size1, int size2) {
    __shared__ long long shared[1024];
    
    int idx = threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (idy < size1) {
        shared[idx] = array1[idy]; // Original line
    } else if (idx < size2 - size1) {
        shared[idx] = array2[idx + 1]; // Modified line: shift index by +1
    } else {
        shared[idx] = 0; // Sentinel value
    }
    
    __syncthreads();
    
    int outIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (outIdx < size1 + size2 - size1) {
        output[outIdx] = atomicMin(&shared[idx], shared[idx]);
    }
}
