// task: Compute stress propagation across a deformable mesh (float3 forces, float3x3 stiffness_matrix, shared memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   forces: pointer to float3 force vectors for each vertex
//        stiffness_matrices: pointer to float3x3 stiffness matrices for each vertex
//        displacements: pointer to float3 displacement vectors for each vertex
//        num_vertices: number of vertices in the mesh
// bounds: num_vertices > 0, forces and stiffness_matrices are properly aligned for float3x3
// launch: gridDim.x * blockDim.x = num_vertices

extern "C" __global__ void kernel_entry(float* forces, const float* stiffness_matrices, const float* displacements, int num_vertices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_vertices) return;

    // Shared memory for force and displacement
    __shared__ float s_forces[3];
    __shared__ float s_displacements[3];

    // Load data into shared memory
    s_forces[0] = forces[idx * 3 + 0];
    s_forces[1] = forces[idx * 3 + 1];
    s_forces[2] = forces[idx * 3 + 2];
    s_displacements[0] = displacements[idx * 3 + 0];
    s_displacements[1] = displacements[idx * 3 + 1];
    s_displacements[2] = displacements[idx * 3 + 2];

    __syncthreads();

    // Load stiffness matrix
    float K[9];
    K[0] = stiffness_matrices[idx * 9 + 0]; K[1] = stiffness_matrices[idx * 9 + 1]; K[2] = stiffness_matrices[idx * 9 + 2];
    K[3] = stiffness_matrices[idx * 9 + 3]; K[4] = stiffness_matrices[idx * 9 + 4]; K[5] = stiffness_matrices[idx * 9 + 5];
    K[6] = stiffness_matrices[idx * 9 + 6]; K[7] = stiffness_matrices[idx * 9 + 7]; K[8] = stiffness_matrices[idx * 9 + 8];

    // Compute stress
    float stress[3];
    stress[0] = K[0] * s_displacements[0] + K[1] * s_displacements[1] + K[2] * s_displacements[2];
    stress[1] = K[3] * s_displacements[0] + K[4] * s_displacements[1] + K[5] * s_displacements[2];
    stress[2] = K[6] * s_displacements[0] + K[7] * s_displacements[1] + K[8] * s_displacements[2];

    // Store result
    forces[idx * 3 + 0] = s_forces[0] + stress[0];
    forces[idx * 3 + 1] = s_forces[1] + stress[1];
    forces[idx * 3 + 2] = s_forces[2] + stress[2];

    __syncthreads();
}
