// task: Affinity Prop: Combine `r` and `a` to get criterion matrix `r+a` (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void combine_r_a(float* r, float* a, float* c, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        c[i] = r[i] + a[i]; // Remove atomicAdd to introduce WAW race
    }
}

extern "C" __global__ void kernel_entry(float* r, float* a, float* c, int n) {
    combine_r_a(r, a, c, n);
}
