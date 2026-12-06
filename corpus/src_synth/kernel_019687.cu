// task: Compute cross product of two 3D vectors (float3).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - pointer to the first vector, b - pointer to the second vector, result - pointer to store the result
// bounds: none, assumes valid pointers and size 3 for input vectors and output result
// launch: grid-stride loop over elements; block size 1x1x1; grid size N/1xN/1x1 where N is a multiple of 3

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    // Compute cross product components
    float x = a[idx + 1] * b[idx + 2] - a[idx + 2] * b[idx + 1];
    float y = a[idx + 2] * b[idx]   - a[idx]   * b[idx + 2];
    float z = a[idx]   * b[idx + 1] - a[idx + 1] * b[idx];

    // Store the result
    result[idx] = x;
    result[idx + 3] = y;
    result[idx + 6] = z;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
