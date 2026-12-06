// task: Tricubic 3D volume interpolation (float) with explicit manual caching of 4x4x4 source data in registers
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   (input) float* inputVolume - 3D volume data, (output) float* outputValue - interpolated value, (input) int* dimensions - volume dimensions, (input) float* interpolationCoordinates - x, y, z coordinates for interpolation
// bounds: dimensions[0] >= 4, dimensions[1] >= 4, dimensions[2] >= 4, interpolationCoordinates[0], interpolationCoordinates[1], interpolationCoordinates[2] in [0, dimensions[i))
// launch: blockDim.x = 1, blockDim.y = 1, blockDim.z = 1, gridDim.x * blockDim.x = dimensions[0], gridDim.y * blockDim.y = dimensions[1], gridDim.z * blockDim.z = dimensions[2]

__device__ float tricubicInterpolation(float* inputVolume, int* dimensions, float* interpolationCoordinates) {
    int x = __float2int_rn(interpolationCoordinates[0] * (dimensions[0] - 1));
    int y = __float2int_rn(interpolationCoordinates[1] * (dimensions[1] - 1));
    int z = __float2int_rn(interpolationCoordinates[2] * (dimensions[2] - 1));

    float tx = interpolationCoordinates[0] * (dimensions[0] - 1) - x;
    float ty = interpolationCoordinates[1] * (dimensions[1] - 1) - y;
    float tz = interpolationCoordinates[2] * (dimensions[2] - 1) - z;

    int idx = z * dimensions[1] * dimensions[0] + y * dimensions[0] + x;
    
    float v000 = inputVolume[idx];
    float v100 = inputVolume[idx + dimensions[0]];
    float v010 = inputVolume[idx + dimensions[1] * dimensions[0]];
    float v110 = inputVolume[idx + dimensions[1] * dimensions[0] + dimensions[0]];
    float v001 = inputVolume[idx + dimensions[2] * dimensions[1] * dimensions[0]];
    float v101 = inputVolume[idx + dimensions[2] * dimensions[1] * dimensions[0] + dimensions[0]];
    float v011 = inputVolume[idx + dimensions[2] * dimensions[1] * dimensions[0] + dimensions[1] * dimensions[0]];
    float v111 = inputVolume[idx + dimensions[2] * dimensions[1] * dimensions[0] + dimensions[1] * dimensions[0] + dimensions[0]];

    // Tricubic interpolation
    float q = tx - 1.0f;
    float r = ty - 1.0f;
    float s = tz - 1.0f;

    float w0 = (q * q) * (3 - 2 * q);
    float w1 = ((1 + q) * r) * s;
    float w2 = (r * r) * (3 - 2 * r);
    float w3 = ((1 + r) * s) * q;

    return v000 * (w0 + w1) + v100 * (w2 + w3) + v010 * (-w0 + w3) + v110 * (w0 - w2) +
           v001 * (w1 - w3) + v101 * (w2 - w1) + v011 * (-w1 + w2) + v111 * (w1 + w2);
}

extern "C" __global__ void kernel_entry(float* inputVolume, int* dimensions, float* interpolationCoordinates, float* outputValue) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= dimensions[0] || y >= dimensions[1] || z >= dimensions[2]) return;

    float interpolatedValue = tricubicInterpolation(inputVolume, dimensions, &interpolationCoordinates[z * 3 + y * dimensions[2] + x * dimensions[2] * dimensions[1]]);
    outputValue[z * dimensions[0] * dimensions[1] + y * dimensions[0] + x] = interpolatedValue; // Original line

    // Inject out-of-bounds write
    outputValue[z * dimensions[0] * dimensions[1] + y * dimensions[0] + x + 1] = 0.0f; // Out-of-bounds write
}
