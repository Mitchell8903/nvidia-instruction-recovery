// task: Re-triangulate a polygon to include a constrained edge (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* indices, int num_vertices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_vertices) return;

    // Accessing shared memory safely with bounds check
    if (idx > 0 && idx < num_vertices - 1) {
        output[idx] = input[indices[idx]];
    } else if (idx == 0) {
        output[idx] = input[indices[0]];
    } else if (idx == num_vertices - 1) {
        output[idx] = input[indices[num_vertices - 1]];
    }
}
