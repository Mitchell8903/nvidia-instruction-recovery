// task: Compute gradient for Dense layer bias (db) (float, reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   db_ptr: pointer to output bias gradients (float*), g_ptr: pointer to input gradients (float*), n: number of neurons in the layer (int)
// bounds: db_ptr must be valid for at least 1 float, g_ptr must be valid for at least n floats
// launch: grid size should be 1, block size should be equal to or greater than n

extern "C" __global__ void kernel_entry(float* db_ptr, const float* g_ptr, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid <= n) {  // Out-of-bounds write vulnerability
        atomicAdd(&db_ptr[tid], g_ptr[tid]);
    }
}
