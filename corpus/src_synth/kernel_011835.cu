// task: Chained hash table update (int key, int new_val) in array of fixed-size shared memory arrays
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - int, index of the array to update; new_val - int, value to set at that index
// bounds: key is within [0, sharedMemSize)
// launch: grid size 1, block size sharedMemSize

extern "C" __global__ void kernel_entry(int* sharedMem, int key, int new_val) {
    long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    
    if (idx == static_cast<long long>(key)) {
        sharedMem[idx] = new_val;
    }

    __syncthreads();
}
