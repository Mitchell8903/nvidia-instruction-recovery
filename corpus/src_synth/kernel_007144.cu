// task: Apply a constraint to maintain a fixed angle between three atoms (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x1, y1, z1 - coordinates of atom 1
//         x2, y2, z2 - coordinates of atom 2 (fixed)
//         x3, y3, z3 - coordinates of atom 3
//         angle - target angle in degrees
// bounds: atoms are within a reasonable distance from each other
// launch: grid-stride loop over all triplets of atoms

extern "C" __global__ void kernel_entry(float* x1s, float* y1s, float* z1s,
                                        float* x2s, float* y2s, float* z2s,
                                        float* x3s, float* y3s, float* z3s,
                                        float angle)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= gridDim.x * blockDim.x || j >= gridDim.y * blockDim.y ||
        k >= gridDim.z * blockDim.z)
    {
        return;
    }

    float x1 = x1s[i];
    float y1 = y1s[i];
    float z1 = z1s[i];

    float x2 = x2s[j];
    float y2 = y2s[j];
    float z2 = z2s[j];

    float x3 = x3s[k];
    float y3 = y3s[k];
    float z3 = z3s[k];

    // Calculate vectors
    float dx12 = x1 - x2;
    float dy12 = y1 - y2;
    float dz12 = z1 - z2;

    float dx32 = x3 - x2;
    float dy32 = y3 - y2;
    float dz32 = z3 - z2;

    // Calculate dot products and magnitudes
    float dot1 = dx12 * dx32 + dy12 * dy32 + dz12 * dz32;
    float mag1 = sqrtf(dx12 * dx12 + dy12 * dy12 + dz12 * dz12);
    float mag2 = sqrtf(dx32 * dx32 + dy32 * dy32 + dz32 * dz32);

    // Calculate cosine of the angle
    float cosAngle = dot1 / (mag1 * mag2);

    // Calculate sine of the angle using trigonometric identity
    float sinAngle = sqrtf(1.0f - cosAngle * cosAngle);

    // Calculate the current angle in radians
    float currentAngle = acosf(cosAngle);

    // Calculate the desired change in the dot product to achieve the target angle
    float deltaDot = (angle / 180.0f) * M_PI * sinAngle;

    // Calculate the necessary adjustment to the coordinates of atom 3
    float dx = -deltaDot * dy12 * dz32 + deltaDot * dz12 * dy32;
    float dy = -deltaDot * dz12 * dx32 + deltaDot * dx12 * dz32;
    float dz = -deltaDot * dx12 * dy32 + deltaDot * dy12 * dx32;

    // Apply the adjustment to atom 3
    x3s[k] += dx;
    y3s[k] += dy;
    z3s[k] += dz;
}
