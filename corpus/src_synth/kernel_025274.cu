// task: General: Perform bitwise OR operation on two int arrays
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* a, int* b, int* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Out-of-bounds read by changing '<' to '<='
        c[idx] = a[idx] | b[idx];
    }
}
