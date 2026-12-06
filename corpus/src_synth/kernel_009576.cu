// task: Identify unique fragment ions across multiple spectra (float, hash set)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   spectra[]: input array of float values representing spectra, n_spectra: number of spectra, n_peaks: number of peaks per spectrum
// bounds: spectra[i][j] >= 0.0 for all i, j; n_spectra > 0; n_peaks > 0
// launch: block size should be a power of two to minimize bank conflicts

__device__ __forceinline__
bool findUniqueFragment(float ion, float* ions, int count) {
    for (int i = 0; i < count; ++i) {
        if (ions[i] == ion) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* spectra, float* result, int n_spectra, int n_peaks) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    if (tid >= n_peaks * n_spectra) return;

    const int spectrum_id = tid / n_peaks;
    const int peak_id = tid % n_peaks;
    float ion = spectra[spectrum_id * n_peaks + peak_id]; // Original line

    __shared__ float shared_ions[256];
    if (tid < 256) {
        shared_ions[tid] = -1.0f; // Initialize with a value not in the spectrum range
    }
    __syncthreads();

    bool is_unique = findUniqueFragment(ion, shared_ions, 256);
    if (is_unique) {
        int index = atomicAdd(result + spectrum_id * n_peaks, 1);
        if (index < n_peaks) {
            result[spectrum_id * n_peaks + index] = ion; // Original line
        }
    }

    __syncthreads();
}
