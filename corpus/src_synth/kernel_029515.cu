// task: Compute face normal orientations and correct if flipped (bool flag)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* faceNormals, int* flipFlags, int numFaces) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numFaces) return;

    float normalX = faceNormals[idx * 3];
    float normalY = faceNormals[idx * 3 + 1]; // Out-of-bounds read here
    float normalZ = faceNormals[idx * 3 + 2];

    // Example of a simple flip check based on dot product with camera direction
    float cameraDirection[3] = {0.0f, 0.0f, -1.0f}; // Camera looking down the negative Z-axis for this example
    if (normalX * cameraDirection[0] + normalY * cameraDirection[1] + normalZ * cameraDirection[2] < 0) {
        flipFlags[idx] = 1;
    } else {
        flipFlags[idx] = 0;
    }
}
