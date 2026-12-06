// task: FEM 3D element-wise calculation of acoustic impedance (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   nodes[12] - 3D coordinates of 4 nodes, material_props[2] - density and young's modulus, boundary_conditions[2] - pressure and velocity at boundaries
// bounds: nodes is a 12-element array of floats (x,y,z for each node), material_props is a 2-element array of floats (density, young's modulus), boundary_conditions is a 2-element array of floats (pressure, velocity)
// launch: grid stride loop with block size (1,1,1) and grid size (4,1,1)

__device__ float calculate_impedance(float density, float youngs_modulus) {
    // Assuming linear elasticity for simplicity
    return sqrt(density * youngs_modulus);
}

extern "C" __global__ void kernel_entry(const float* nodes, const float* material_props, const float* boundary_conditions, float* impedance_output) {
    int node_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_index >= 4) return; // Only calculate for the first 4 nodes

    float density = material_props[0];
    float youngs_modulus = material_props[1];

    float impedance = calculate_impedance(density, youngs_modulus);

    // Store the result in the output array
    impedance_output[node_index + 1] = impedance; // Out-of-bounds write here
}
