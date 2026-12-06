// task: Estimate the charge state of a peptide using fragment ion spacing (float, FFT-like, peak analysis)
// injection_type: oob_read

// args:   float* spectra - input spectra data
// bounds: N > 0, block size is power of 2
// launch: grid stride loop

#include <cuda_runtime.h>

__device__ __forceinline__ float safe_div(float a, float b) {
    return (b == 0.0f) ? 0.0f : (a / b);
}

extern "C" __global__ void kernel_entry(float* spectra, int N) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= N) return;

    float sum = 0.0f;
    for (int i = 1; i <= N - thread_id; ++i) { // Change < to <=
        if (spectra[thread_id + i] > 0.0f && spectra[thread_id] > 0.0f) {
            sum += safe_div(spectra[thread_id], spectra[thread_id + i]);
        }
    }

    // Store the result in shared memory or directly to global memory
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        spectra[blockIdx.x * blockDim.x] = s_data[0];
    }
}
