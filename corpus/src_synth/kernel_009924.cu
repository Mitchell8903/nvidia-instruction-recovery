// task: Apply a Gaussian filter to 1D MS spectra using `double` precision (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   spectrum_data - input array of double precision values representing the MS spectrum
// bounds: spectrum_size is the size of the input array, must be positive
// launch: gridDim.x * blockDim.x >= spectrum_size

extern "C" __global__ void kernel_entry(double* spectrum_data, const int spectrum_size) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= spectrum_size) return;

    double sum = 0.0;
    double weight_sum = 0.0;
    const double sigma = 1.0; // Standard deviation for Gaussian kernel

    for (long long i = -5; i <= 5; ++i) {
        const long long idx = index + i;
        if (idx < 0 || idx >= spectrum_size) continue;

        double weight = exp(-i * i / (2.0 * sigma * sigma));
        sum += spectrum_data[idx] * weight;
        weight_sum += weight;
    }

    __shared__ double shared_data[16];
    shared_data[threadIdx.x] = sum / weight_sum;
    __syncthreads();

    // Reduce the shared data to a single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        spectrum_data[index] = shared_data[0];
    }
}
