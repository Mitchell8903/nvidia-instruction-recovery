// task: 1D lifting scheme DWT for integer data (Haar, int32)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array, size - number of elements
// bounds: size must be a power of 2
// launch: gridDim.x * blockDim.x must be equal to size

extern "C" __global__ void kernel_entry(int32_t* data, int32_t size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Haar wavelet lifting scheme
    const int N = size;
    for (int s = 1; s <= N / 2; s <<= 1) {
            if (idx < s) {
                const int even_idx = idx * 2;
                const int odd_idx = even_idx + s;
                const int32_t a = data[even_idx];
                const int32_t b = data[odd_idx];
                data[even_idx] = (a + b) / 2;
                data[odd_idx] = (b - a) / 2;
            }
        __syncthreads();
    }

    __syncthreads();
}
