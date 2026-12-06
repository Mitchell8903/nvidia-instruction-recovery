// task: Calculate the critical temperature of a phase transition using finite-size scaling (double, Binder cumulant extrapolation)
// injection_type: war_data_race

// args:   Tc_true - true critical temperature
// bounds: N >= 1
// launch: grid-stride loop, any block size

#include <cuda_runtime.h>

__device__ double binder_cumulant(double *data, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += data[i] * data[i];
    }
    return sum / n;
}

extern "C" __global__ void kernel_entry(double *data, double *results, int N, double Tc_true) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Calculate Binder cumulant
    double cumulant = binder_cumulant(data + idx, N - idx);

    __syncthreads();  // Add synchronization barrier here

    // Scale by critical temperature and store result
    results[idx] = cumulant / Tc_true;
}
