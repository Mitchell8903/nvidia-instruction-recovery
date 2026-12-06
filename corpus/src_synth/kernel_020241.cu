// task: Compute Binder cumulant for critical point analysis (float, E^2 and E^4 moments)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *e2: Pointer to E^2 moment array
//        float *e4: Pointer to E^4 moment array
//        float *output: Pointer to output Binder cumulant array
// bounds: e2 and e4 arrays have the same size, at least 1 element
// launch: Grid stride loop; each thread processes one element

__device__ __forceinline__
float compute_binder_cumulant(float e2, float e4) {
    return e4 / (3.0f * e2 * e2);
}

extern "C" __global__ void kernel_entry(const float *e2, const float *e4, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change "<" to "<=" to make the bounds guard vulnerable
        output[idx] = compute_binder_cumulant(e2[idx], e4[idx]);
    }
}
