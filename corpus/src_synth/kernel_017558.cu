// task: Compute N 3D vector projections onto a plane (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_vectors: input 3D vectors, n_vectors: number of vectors, plane_normal: normal vector of the plane, output_projections: output projection points
// bounds: input_vectors and output_projections must have at least n_vectors elements
// launch: gridDim.x * blockDim.x >= n_vectors

extern "C" __global__ void kernel_entry(float* input_vectors, int n_vectors, float3 plane_normal, float* output_projections) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= static_cast<long long>(n_vectors)) { // Change < to <=
        float dot_product = input_vectors[i * 3] * plane_normal.x +
                           input_vectors[i * 3 + 1] * plane_normal.y +
                           input_vectors[i * 3 + 2] * plane_normal.z;
        
        output_projections[i * 3] = input_vectors[i * 3] - dot_product * plane_normal.x;
        output_projections[i * 3 + 1] = input_vectors[i * 3 + 1] - dot_product * plane_normal.y;
        output_projections[i * 3 + 2] = input_vectors[i * 3 + 2] - dot_product * plane_normal.z;
    }
}
