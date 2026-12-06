// task: Compute 40 Mel filter bank energies from float power spectrum, storing in shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   powerspectrum: float* - input power spectrum, length 1024
// bounds: powerspectrum is always of size 1024
// launch: grid-stride loop, block size 32

__device__ float mel_filter_bank(int index) {
    // Example Mel filter bank formula (simplified)
    return (index - 25.0f) * (index - 25.0f);
}

extern "C" __global__ void kernel_entry(float* powerspectrum, float* output, int numFilters) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int totalThreads = blockDim.x * gridDim.x;

    for (int i = tid + bid * blockDim.x; i < numFilters; i += totalThreads) {
        output[i] = 0.0f; // Removed atomicAdd and if guard
        for (int j = 0; j < 1024; ++j) {
            output[i] += powerspectrum[j] * mel_filter_bank(j); // Non-atomic write
        }
    }
}
