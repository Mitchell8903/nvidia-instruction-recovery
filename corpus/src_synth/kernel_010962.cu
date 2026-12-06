// task: Aggregate exposure across multiple legal entities (double, shared memory reduction, atomic update)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* exposures, double* result, int num_entities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entities) return;

    extern __shared__ double s_exposures[];

    s_exposures[threadIdx.x] = 0.0;
    __syncthreads();

    while (idx < num_entities) {
        atomicAdd(&s_exposures[0], exposures[idx]);
        idx += blockDim.x * gridDim.x;
    }

    __syncthreads();
    if (threadIdx.x == 0) result[blockIdx.x] = s_exposures[1]; // Out-of-bounds write
}
