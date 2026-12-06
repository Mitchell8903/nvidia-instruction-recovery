// task: Compute log-prior for high-resolution image details (double, Gaussian MRF)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   img_ptr: input image data (double*), width: image width (int), height: image height (int)
// bounds: width > 0, height > 0
// launch: grid-stride loop over image pixels

extern "C" __global__ void kernel_entry(double* img_ptr, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long linearIdx = idx / width * width + (idx % width);

    if (linearIdx >= static_cast<long long>(width * height)) return;

    double value = img_ptr[linearIdx];
    if (value < 0.0 || value > 1.0) {
        // Handle out-of-range values
        value = 0.5;
    }

    double log_prior = -0.5 * value * value; // Simplified Gaussian MRF log-prior

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    img_ptr[linearIdx] = log_prior;
}
