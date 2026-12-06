// task: Calculate entropy of MS/MS spectra (float, log-transform, summation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float array of spectrum intensities
// bounds: 0 <= i < N for input[i]
// launch: 1D grid with size N/256 + 1, block size 256

extern "C" __global__ void kernel_entry(float* output, const float* input, int N) {
    extern __shared__ float shared[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = bid * blockDim.x * 2 + tid;

    if (i >= N / 256) return;

    float local_sum = 0.0f;
    for (int j = 0; j < 256 && i + j <= N; ++j) { // OOB read introduced here
        float intensity = input[i + j];
        if (intensity > 0.0f) {
            local_sum += -intensity * logf(intensity);
        }
    }

    shared[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bid] = shared[0];
    }
}
