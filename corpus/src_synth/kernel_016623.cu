// task: Update `double` precision total accumulated value from `float` event contributions, using `atomic_add`.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void update_total(double *total, float contribution) {
    atomicAdd(total, static_cast<double>(contribution));
}

extern "C" __global__ void kernel_entry(double *d_total, const float *d_contributions, int n_events) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= n_events; i += blockDim.x * gridDim.x) { // OOB WRITE
        update_total(d_total, d_contributions[i]);
    }
}
