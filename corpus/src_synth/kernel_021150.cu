// task: Compute angle between two 2D vectors (float, atan2f)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a[3]: input vector 1, b[3]: input vector 2
// bounds: none
// launch: grid-stride loop over all threads, block size must be 1

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Compute dot product and magnitudes
    float dotProduct = a[idx * 2] * b[idx * 2] + a[idx * 2 + 1] * b[idx * 2 + 1];
    float magnitudeA = a[idx * 2] * a[idx * 2] + a[idx * 2 + 1] * a[idx * 2 + 1];
    float magnitudeB = b[idx * 2] * b[idx * 2] + b[idx * 2 + 1] * b[idx * 2 + 1];

    // Compute angle using atan2f
    result[0] = atan2f(sqrtf(magnitudeA) * sqrtf(magnitudeB), dotProduct); // WAW race here
}
