// task: Calculation of Schroeder decay curve for reverberation time (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   h_output: output array to store the Schroeder decay curve, float*
//        n_samples: number of samples in the curve, int
//        alpha: decay factor, float
// bounds: 0 <= n_samples <= 1024
// launch: grid stride loop with fixed block size (e.g., 256 threads)
extern "C" __global__ void kernel_entry(float* h_output, int n_samples, float alpha) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_samples) return;

    long long i = static_cast<long long>(tid);
    while (i < n_samples) {
        h_output[tid] += alpha * h_output[i];
        i *= 2LL;
    }
    h_output[tid] = 0.0f; // Removed __syncthreads() here
}
