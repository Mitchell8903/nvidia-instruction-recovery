// task: Calculate the Pearson correlation between two sparse spectra (`int8` intensities, `float` results)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spectra1: pointer to first spectrum of size N
//         spectra2: pointer to second spectrum of size N
//         N:        number of elements in the spectra
// bounds: 0 <= i < N for all indices
// launch: grid-stride loop with block size 256

__device__ float dot_product(int8_t* spectra1, int8_t* spectra2, long long N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    while (i < N) {
        sum += (float)spectra1[i] * spectra2[i];
        i += blockDim.x * gridDim.x;
    }
    return sum;
}

__device__ float norm(int8_t* spectra, long long N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    while (i < N) {
        sum += (float)spectra[i] * (float)spectra[i];
        i += blockDim.x * gridDim.x;
    }
    return sqrt(sum);
}

extern "C" __global__ void kernel_entry(int8_t* spectra1, int8_t* spectra2, float* result, long long N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1) {
        float d1 = dot_product(spectra1, spectra1, N);
        float d2 = dot_product(spectra2, spectra2, N);
        float dot = dot_product(spectra1, spectra2, N);
        *result = dot / (sqrt(d1) * sqrt(d2));
    }
}
