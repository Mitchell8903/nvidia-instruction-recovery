// task: Reorder dimensions of a 4D tensor (e.g. (0,3,1,2)), float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void reorder(float* __restrict__ data, int n0, int n1, int n2, int n3) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n0 * n1 * n2 * n3) {
        int i0 = tid / (n1 * n2 * n3);
        int t1 = tid % (n1 * n2 * n3);
        int i1 = t1 / (n2 * n3);
        int t2 = t1 % (n2 * n3);
        int i2 = t2 / n3;
        int i3 = t2 % n3;

        long long src_index = (i0 * n1 + i1) * n2 * n3 + i2 * n3 + i3;
        long long dst_index = (i0 * n3 + i3) * n1 * n2 + i1 * n2 + i2;

        data[dst_index] = 42.0f; // Non-atomic write
    }
}

extern "C" __global__ void kernel_entry(float* __restrict__ input, float* __restrict__ output, int n0, int n1, int n2, int n3) {
    reorder(output, n0, n1, n2, n3);
}
