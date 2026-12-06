// task: Compute Euclidean distance between two float vectors
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* x, const float* y, float* output, int n) {
    // args:   x - input vector 1, y - input vector 2, output - distance output, n - number of elements in the vectors
    // bounds: n > 0
    // launch: gridDim.x * blockDim.x >= n

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            float diff = x[idx * n + i] - y[idx * n + i];
            sum += diff * diff;
        }
        output[idx] = sqrtf(sum); // Removed atomicAdd, no if guard
    }
}
