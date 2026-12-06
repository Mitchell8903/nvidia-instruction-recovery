// task: Compute per-vertex curvature (mean curvature) for a mesh (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* normals, float* curvatures, int numVertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numVertices) return;

    // Compute the mean curvature for each vertex
    // Assume each vertex has 3 neighbors (this is a simplification for demonstration)
    float n1[3], n2[3], n3[3];
    n1[0] = normals[idx * 3 + 0]; n1[1] = normals[idx * 3 + 1]; n1[2] = normals[idx * 3 + 2];
    n2[0] = normals[(idx + 1) % numVertices * 3 + 0]; n2[1] = normals[(idx + 1) % numVertices * 3 + 1]; n2[2] = normals[(idx + 1) % numVertices * 3 + 2];
    n3[0] = normals[(idx + 3) % numVertices * 3 + 0]; n3[1] = normals[(idx + 3) % numVertices * 3 + 1]; n3[2] = normals[(idx + 3) % numVertices * 3 + 2];

    // Mean curvature is the average of the principal curvatures
    float meanCurvature = (n1[0] * (n2[0] - n3[0]) + n1[1] * (n2[1] - n3[1]) + n1[2] * (n2[2] - n3[2])) / 6.0f;

    curvatures[idx] = meanCurvature;
}
