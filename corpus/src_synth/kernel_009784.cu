// task: Calculate the fraction of total ion current contributed by reporter ions (float, sum, division)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   nreporters: number of reporter ions (int)
//         ntotal:     total number of ions (int)
//         icurrents:  array of ion currents (float*), length ntotal
//         rcurrents:  array of reporter currents (float*), length nreporters
// bounds: nreporters <= ntotal
// launch: grid stride, nreporters blocks, 1 thread per block
extern "C" __global__ void kernel_entry(int nreporters, int ntotal, float* icurrents, float* rcurrents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nreporters) return;

    float reporter_current = rcurrents[idx];
    // Removed __syncthreads() here

    float sum_rcurrents = 0.0f;
    for (int i = 0; i < ntotal; ++i) {
        sum_rcurrents += icurrents[i];
    }
    __syncthreads();

    if (idx == 0) {
        rcurrents[0] = reporter_current / sum_rcurrents;
    }
}
