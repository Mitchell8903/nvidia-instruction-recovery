// task: Compute empirical cumulative distribution function (ECDF) from samples (floats).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* d_samples - input samples, size N
//         int N              - number of samples
//         float* d_ecdf      - output ECDF values, size N+1 (0 and 1 included)
// bounds: N > 0
// launch: grid-stride loop with 1 block and N threads

__device__ __forceinline__ void computeECDF(float sample, int count, float* ecdf) {
    if (sample <= ecdf[count]) {
        ecdf[count] += 1.0f;
    }
}

extern "C" __global__ void kernel_entry(const float* d_samples, int N, float* d_ecdf) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    __shared__ float s_min, s_max;
    s_min = s_max = d_samples[idx];

    // Find local min and max
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset) {
            s_min = fminf(s_min, __shfl_down_sync(0xFFFFFFFF, s_min, offset));
            s_max = fmaxf(s_max, __shfl_down_sync(0xFFFFFFFF, s_max, offset));
        }
    }

    // Shared reduction to find global min and max
    if (threadIdx.x == 0) {
        d_ecdf[idx] = s_min;
        d_ecdf[N + idx] = s_max;
    }

    // Compute ECDF for each thread
    float my_sample = d_samples[idx];
    int count = 0;
    while (count < N && d_ecdf[count + 1] <= my_sample) {
        count++;
    }

    computeECDF(my_sample, count, d_ecdf);
}
