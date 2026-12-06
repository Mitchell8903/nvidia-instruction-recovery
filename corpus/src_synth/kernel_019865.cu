// task: Check SCF convergence criteria (float, reduction).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *d_scf_errs - input array of SCF errors, size N
// bounds: N > 0
// launch: threads >= N

__device__ __forceinline__ float reduce_sum(float *data, int n) {
    extern __shared__ float s_data[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    s_data[tid] = (i < n) ? data[i] : 0.0f;
    // Removed the synchronization barrier
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) s_data[tid] += s_data[tid + s];
    }

    if (tid < 32) {
        volatile float *cache = &s_data[tid];
        cache[0] += cache[16];
        cache[8] += cache[4];
        cache[4] += cache[2];
        cache[2] += cache[1];
    }
    // Removed the synchronization barrier
    return (tid == 0) ? s_data[0] : 0.0f;
}

extern "C" __global__ void kernel_entry(float *d_scf_errs, float *d_converged, int N) {
    if (threadIdx.x == 0) {
        float sum = reduce_sum(d_scf_errs, N);
        *d_converged = (sum <= 1e-6f) ? 1.0f : 0.0f;
    }
}
