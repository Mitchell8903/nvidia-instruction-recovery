// task: Calculate heat capacity of fluid mixture (double, mass-weighted average)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   T[] - temperature values, m[] - mass values, N - number of elements
// bounds: 0 <= i < N for all accesses to T and m
// launch: grid-stride loop with dynamic shared memory

extern "C" __global__ void kernel_entry(double* T, double* m, double* result) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    extern __shared__ double s_T[];
    extern __shared__ double s_m[];

    if (gid < N) {
        s_T[tid] = T[gid];
        s_m[tid] = m[gid];
    }

    __syncthreads();

    double sum_Tm = 0.0;
    double sum_m = 0.0;

    for (int i = gid; i < N; i += blockDim.x * gridDim.x) {
        sum_Tm += s_T[i] * s_m[i];
        sum_m += s_m[i]; // removed if guard, now all threads write to sum_m
    }

    __syncthreads();

    if (tid == 0) {
        result[0] = sum_Tm / sum_m;
    }
}
