// task: Compute cross product of two 3D vectors (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - input vector 1
//         b - input vector 2
// bounds: none
// launch: (block_size, block_size)
extern "C" __global__ void kernel_entry(const float* a, const float* b, float* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3) {
        result[i] = a[(long long)i] * b[2 - i]; // Removed __syncthreads() here
        result[i] -= a[2 - i] * b[(long long)i];
    }
}
