// task: Combine 4 SGM path costs (float, element-wise minimum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   cost1, cost2, cost3, cost4 - float arrays of length N, paths to compare
// bounds: N > 0, all input arrays are at least N elements long
// launch: grid-stride loop over elements, minimum block size 1

extern "C" __global__ void kernel_entry(float* cost1, float* cost2, float* cost3, float* cost4, float* result, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        result[idx] = min(min(cost1[idx], cost2[idx]), min(cost3[idx], cost4[idx]));
    }
}
