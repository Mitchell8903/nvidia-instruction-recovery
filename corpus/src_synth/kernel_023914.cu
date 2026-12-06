// task: Batched root counting for N float functions over fixed intervals
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* values,  // [N]: Input function values at points
    int* counts,         // [N]: Output count of roots in each interval
    int N                // Number of functions and intervals
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float* f_values = values + idx * 2; // Each function has two points
    int& count = counts[idx];

    count = 0;
    for (int i = 0; i < 1; ++i) { // Grid-stride loop over intervals
        if (f_values[2*i] * f_values[2*i + 1] <= 0.0f) {
            count++;
        }
        __syncthreads(); // Introduce barrier divergence
    }
}
