// task: Compute direct illumination from a single point light (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   lightPos - 3 floats [light position]
// bounds: gridDim.x * blockDim.x must be >= number of points
// launch: one block per point

extern "C" __global__ void kernel_entry(const float* positions, const float* normals, const float* albedos,
                                       int numPoints, float lightPos[3], float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    const float* pos = positions + idx * 3;
    const float* norm = normals + idx * 3;
    const float* albedo = albedos + idx * 4;

    // Compute vector from point to light
    float lightDir[3];
    lightDir[0] = lightPos[0] - pos[0];
    lightDir[1] = lightPos[1] - pos[1];
    lightDir[2] = lightPos[2] - pos[2];

    // Compute distance to light
    float dist = sqrtf(lightDir[0] * lightDir[0] + lightDir[1] * lightDir[1] + lightDir[2] * lightDir[2]);

    // Normalize direction vector
    lightDir[0] /= dist;
    lightDir[1] /= dist;
    lightDir[2] /= dist;

    // Compute dot product of normal and light direction
    float ndotl = norm[0] * lightDir[0] + norm[1] * lightDir[1] + norm[2] * lightDir[2];

    // Clamp negative dot products to 0 (no contribution)
    if (ndotl < 0.0f) ndotl = 0.0f;

    // Compute output as albedo * dot product
    output[idx * 4 + 3] = albedo[3] * ndotl; // Non-atomic write instead of atomicAdd
}
