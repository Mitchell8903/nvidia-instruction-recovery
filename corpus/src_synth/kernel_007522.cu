// task: Apply `delta_p` to update forces in DFSPH (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   delta_p - float*
// bounds: none
// launch: [N] x 1

extern "C" __global__ void kernel_entry(float* delta_p, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Apply delta_p to update forces in DFSPH
        // Vulnerable operation: non-atomic write instead of atomicAdd
        delta_p[idx] = delta_p[idx] + __ldg(&delta_p[idx]);
    }
}
