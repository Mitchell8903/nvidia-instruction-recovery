// task: Evaluate supplier delivery lead time variance (double, per supplier, two-pass reduction).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *lead_times, int num_suppliers, double *variances) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_suppliers) return;

    double sum = 0.0;
    for (long long i = idx; i < num_suppliers; i += gridDim.x * blockDim.x) {
        sum += lead_times[i];
    }

    __shared__ double shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;

    // Removed __syncthreads() here to introduce the race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        variances[idx] = shared_sum[0] / num_suppliers;
    }
}
