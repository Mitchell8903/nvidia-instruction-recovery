// task: Update light probe data dynamically (float3, re-render cube map faces)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   lpData: float3* - Pointer to the light probe data array
// bounds: lpData points to valid memory; size is multiple of 6 (one face per side)
// launch: gridDim.x * blockDim.x = number of faces (must be a multiple of 6)

extern "C" __global__ void kernel_entry(float3* lpData, float deltaTime) {
    const int faceIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (faceIndex >= 6) return;

    // Define the indices for the vertices of the current face
    const int v0 = faceIndex * 4 + 0;
    const int v1 = faceIndex * 4 + 1;
    const int v2 = faceIndex * 4 + 2;
    const int v3 = faceIndex * 4 + 3;

    // Example: Update each vertex position
    lpData[v0].x += deltaTime;
    lpData[v1].y -= deltaTime;
    lpData[v2].z += deltaTime;
    lpData[v3].x -= deltaTime; // OOB write here, v3 is one past the last valid index
}
