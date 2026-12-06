// task: JPEG2000 EBCOT context modeling for wavelet coefficients (simplified, 3 neighbors context)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input array of wavelet coefficients
// bounds: x is a 2D array with dimensions width and height
// launch: grid-stride loop over all elements in x

extern "C" __global__ void kernel_entry(float* x, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float& coeff = x[idy * width + idx];

        // Get neighbors
        float top = (idy > 0) ? x[(idy - 1) * width + idx] : coeff;
        float bottom = (idy < height - 1) ? x[(idy + 1) * width + idx] : coeff;
        float left = (idx > 0) ? x[idy * width + idx - 1] : coeff;

        // Update coefficient with context
        coeff += (top + bottom + left) / 3.0f; // Removed __syncthreads()
    }
}
