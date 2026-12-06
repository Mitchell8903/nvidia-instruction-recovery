// task: Perform a parallel QuickSelect for top-K peaks in a spectrum (float, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   spectrum (input float array), size (int, number of elements in spectrum), k (int, top-K peaks to find)
// bounds: 0 <= i < size for all access to spectrum[i], 1 <= k <= size
// launch: grid-stride loop, shared memory safe, explicit bounds checks

extern "C" __global__ void kernel_entry(float* spectrum, int size, int k) {
    extern __shared__ float shared_spectra[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    // Load data into shared memory
    if (tid < size) {
        shared_spectra[tid] = spectrum[tid];
    }
    __syncthreads();

    // Perform QuickSelect in shared memory
    for (int split = size / 2; split > 0; split /= 2) {
        if (tid < split) {
            if (shared_spectra[tid] < shared_spectra[tid + split]) {
                float temp = shared_spectra[tid];
                shared_spectra[tid] = shared_spectra[tid + split]; // Out-of-bounds write here
                shared_spectra[tid + split] = temp;
            }
        }
        __syncthreads();
    }

    // Copy the k largest elements back to global memory
    if (tid < k) {
        spectrum[bid * blockDim.x + tid] = shared_spectra[tid];
    }
}
