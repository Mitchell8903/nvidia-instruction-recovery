// task: Generate new cuckoo eggs in N dimensions with boundary checks (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* eggs, float* boundsMin, float* boundsMax, int dim, long long numEggs) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numEggs) return;

    for (int i = 0; i < dim; ++i) {
        eggs[idx * dim + i] = boundsMin[i] + (boundsMax[i] - boundsMin[i]) * __sinf(idx);
    }
    // Out-of-bounds write
    eggs[idx * dim + dim] = 1.0f;
}
