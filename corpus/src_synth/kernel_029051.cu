// task: Generate point color based on Z-coordinate (float, float3 output color)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: float* - Input data, each element is a 3D point with X, Y, Z coordinates.
// bounds: input points must be in global memory and accessible by all threads.
// launch: kernel will run with grid-stride loop over the input points.

__device__ float interpolate(float z, float lowZ, float highZ, float lowColor, float highColor) {
    return lowColor + (highColor - lowColor) * ((z - lowZ) / (highZ - lowZ));
}

extern "C" __global__ void kernel_entry(float* input, float3* output, int numPoints, float lowZ, float highZ, float lowColorR, float lowColorG, float lowColorB, float highColorR, float highColorG, float highColorB) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    float3 point;
    point.x = input[idx * 3];
    point.y = input[idx * 3 + 1];
    point.z = input[idx * 3 + 2];

    float colorR = interpolate(point.z, lowZ, highZ, lowColorR, highColorR);
    float colorG = interpolate(point.z, lowZ, highZ, lowColorG, highColorG);
    float colorB = interpolate(point.z, lowZ, highZ, lowColorB, highColorB);

    output[idx].x = colorR;
    output[idx + 1].y = colorG; // Out-of-bounds write
    output[idx].z = colorB;
}
