// task: Compute L2 norm of flow difference (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   F1: float pointer to first flow field
//        F2: float pointer to second flow field
//        N:  number of elements in the flow fields
// bounds: F1 and F2 must be at least N floats long
// launch: Grid size should be at least (N + blockDim.x - 1) / blockDim.x

__device__ float l2norm(float diff) {
    return diff * diff;
}

extern "C" __global__ void kernel_entry(const float* F1, const float* F2, float* L2Norms, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float diff = F1[idx] - F2[idx];
        atomicAdd(L2Norms, l2norm(diff));
    }
}
