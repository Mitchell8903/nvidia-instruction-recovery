// task: Double hashing extract all values (int key, int val) into a global array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys - input array of keys, vals - input array of values, output - output array
// bounds: keys and vals have at least size gridDim.x * blockDim.x, output has at least size gridDim.x * blockDim.x
// launch: any positive grid and block sizes

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= blockDim.x * gridDim.x) {  // One out-of-bounds write vulnerability introduced here
        output[idx] = keys[idx] * 2;
    }
}
