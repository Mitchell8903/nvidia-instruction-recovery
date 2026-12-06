// task: Compute log-magnitude spectrum from 512-point float FFT magnitude
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   magFFT: input array of 512 floats representing the magnitude of a real FFT, logMagFFT: output array of 512 floats for the log-magnitude spectrum
// bounds: magFFT and logMagFFT are at least 512 elements long
// launch: 512 threads in one block

__device__ float safeLog(float value) {
    return value > 0.0f ? log(value) : -1e30f; // Avoid log(0)
}

extern "C" __global__ void kernel_entry(float* magFFT, float* logMagFFT) {
    const int idx = threadIdx.x;

    if (idx < 512) {
        __syncthreads();
        logMagFFT[idx] = safeLog(magFFT[idx]);
    }
}
