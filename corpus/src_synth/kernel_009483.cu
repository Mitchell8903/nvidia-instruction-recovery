// task: Compute wavelet transform coefficients for denoising MS spectra (float, DWT)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   spectra: input float array of MS spectrum, size N
// bounds: N is a power of 2 and greater than or equal to 16
// launch: at least ceil(log2(N)) + 1 blocks, grid stride loop with shared memory

__device__ void computeWaveletCoefficients(float* spectra, int N) {
    extern __shared__ float s_data[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = blockDim.x * blockIdx.x;

    if (gid + tid < N) {
        s_data[tid] = spectra[gid + tid];
    }
    // Removed the first __syncthreads()

    for (int stride = 1; stride < N; stride <<= 1) {
        if ((tid & (stride - 1)) == 0) {
            float a = s_data[tid];
            float d = s_data[tid + stride];
            s_data[tid] = a - d;
            s_data[tid + stride] = a + d;
        }
        __syncthreads();
    }

    if (tid < N / 2) {
        spectra[gid + tid] = s_data[tid];
    }
}

extern "C" __global__ void kernel_entry(float* spectra, int N) {
    computeWaveletCoefficients(spectra, N);
}
