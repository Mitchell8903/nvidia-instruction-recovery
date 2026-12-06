// task: Search a spectral library for similar spectra using `int8` encoded intensities (int8, dot product)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   library: Pointer to int8_t array of spectrum libraries; each spectrum is [length * channels]
//         query: Pointer to int8_t array of a single query spectrum
//         length: Length of each spectrum (number of bins)
//         channels: Number of channels per spectrum
//         num_spectra: Total number of spectra in the library
// bounds: library, query are not null; length, channels, num_spectra are positive integers
// launch: gridDim.x * blockDim.x >= num_spectra; threads per block should be a multiple of length for better coalescing

extern "C" __global__ void kernel_entry(int8_t* library, int8_t* query, int length, int channels, int num_spectra, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int spec_idx = bid * blockDim.x + tid;

    if (spec_idx >= num_spectra) {
        return;
    }

    __shared__ int8_t shared_query[256];
    if (tid < length * channels) {
        shared_query[tid] = query[tid];
    }
    __syncthreads();

    float dot_product = 0.0f;
    for (int i = tid; i < length * channels; i += blockDim.x) {
        dot_product += static_cast<float>(library[spec_idx * length * channels + i]) * shared_query[i];
    }
    __syncthreads();

    // Injected WAW data race
    output[bid] = dot_product;  // Removed threadIdx.x == 0 guard

}
