// task: Affinity Prop: Update availability `a(i,k)` for float data
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* a, float* b, int* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    for (int k = 0; k < n; ++k) {
        if (c[k] == idx) {
            a[idx * n + k] += b[idx];
        }
    }
}
