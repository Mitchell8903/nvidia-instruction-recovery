// task: Generate atomic forces using a machine learning interatomic potential (float, neural network inference)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   positions - positions of atoms in 3D space (float4*), charges - charges of atoms (float*), forces - output forces on atoms (float4*)
// bounds: positions and charges arrays are at least of size numAtoms, forces array is also at least of size numAtoms
// launch: numAtoms must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float4* positions, float* charges, float4* forces, int numAtoms) {
    const int atomId = blockIdx.x * blockDim.x + threadIdx.x;
    if (atomId >= numAtoms) return;

    float4 pos = positions[atomId];
    float charge = charges[atomId];
    float4 netForce = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = 0; j < numAtoms; ++j) {
        if (j == atomId) continue;

        float4 otherPos = positions[j];
        float otherCharge = charges[j];

        float dx = pos.x - otherPos.x;
        float dy = pos.y - otherPos.y;
        float dz = pos.z - otherPos.z;
        float r2 = dx * dx + dy * dy + dz * dz;

        if (r2 <= 0.0f) continue; // Avoid division by zero

        float forceMagnitude = charge * otherCharge / r2;
        float factor = forceMagnitude / r2;
        netForce.x += factor * dx;
        netForce.y += factor * dy;
        netForce.z += factor * dz;
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce barrier divergence

    forces[atomId] = netForce;
}
