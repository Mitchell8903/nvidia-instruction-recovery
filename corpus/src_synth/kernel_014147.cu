// task: 1D inverse Haar DWT on double data (in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in - input array of doubles
// bounds: len must be a power of two
// launch: block size = min(256, len), grid size = (len + 255) / 256
extern "C" __global__ void kernel_entry(double* in) {
    const int len = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure index is within bounds
    if (idx >= len) return;

    double x1 = 0.0, x2 = 0.0;
    double* p = in + idx;

    for (int s = len / 2; s > 0; s /= 2) {
        // Compute the inverse Haar transform
        if (idx >= s) {
            *p = *p; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
            x2 = *(p - s);
        } else {
            double a = (*p + *(p + s)) * 0.5;
            double b = (*p - *(p + s)) * 0.70710678118654755; // sqrt(2) / 2
            x1 = a;
            x2 = b;
        }
        *p-- = x1;
        *(p - s) = x2;

        // Ensure index is within bounds
        if (idx >= s) return;
    }

    // Store the final result
    *p = x1;
}
