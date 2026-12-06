// task: Calculate entropy of k-mer frequencies in a genomic region, `float` output.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   freqs - pointer to array of k-mer frequencies (float)
// bounds: N >= 1
// launch: grid-stride loop over each frequency; block size <= N
extern "C" __global__ void kernel_entry(float* freqs, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) { // Removed __syncthreads() here
            sum += freqs[i] * log2f(freqs[i]);
        }
        freqs[idx] = -sum / log2f(N);
    }
}
