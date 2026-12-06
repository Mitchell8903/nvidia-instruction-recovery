// task: Compute 1D batched C2R float IFFT from Hermitian packed input
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: pointer to Hermitian-packed complex input
// bounds: data points must be a power of two
// launch: gridDim.x * blockDim.x must equal the number of points

extern "C" __global__ void kernel_entry(float* data, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Hermitian packing means that for real output, we only need to process half of the array
    if (idx > n / 2) return;

    float Re = data[2 * idx];
    float Im = data[2 * idx + 1];

    float Rsum = 0.0f;
    float Isum = 0.0f;

    for (int k = 0; k < n; ++k) {
        int j = (k * idx) % n;
        if (j >= n / 2) continue; // Skip redundant computations due to Hermitian symmetry

        Rsum += data[2 * j] * cos(2.0f * M_PI * k * idx / n) + data[2 * j + 1] * sin(2.0f * M_PI * k * idx / n);
        Isum -= data[2 * j] * sin(2.0f * M_PI * k * idx / n) + data[2 * j + 1] * cos(2.0f * M_PI * k * idx / n);
    }

    Rsum /= n;
    Isum /= n;

    data[2 * idx] = Rsum;
    data[2 * idx + 1] = Isum;
}
