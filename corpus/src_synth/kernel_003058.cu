// task: Read triangle index data from global memory (int).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* triangles, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *output) return; // Bounds check

    int triangle_index = triangles[idx];
    if (triangle_index < 0 || triangle_index >= *output) return; // Bounds check

    output[triangle_index] = idx + 1; // Out-of-bounds write
}
