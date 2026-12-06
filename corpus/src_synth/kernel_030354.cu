// task: FEM mesh vertex shader for visualization (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* output, int num_vertices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_vertices) { // Introduce out-of-bounds read by changing '<' to '<='
        output[idx] = vertices[idx] * 2.0f; // Shift index by +1
    }
}
