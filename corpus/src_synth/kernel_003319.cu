// task: Emit photons from a light source (float3, direction, power)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   lightPos - float3 position of the light source
//         lightDir - float3 direction of the light emission
//         lightPow - float power of the light emission
// bounds: none, assumes 1D grid where each thread emits one photon
// launch: 1D grid with N threads

extern "C" __global__ void kernel_entry(float3* photons, const float3 lightPos, const float3 lightDir, const float lightPow) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Calculate the direction from the light source to the point
    float3 dir = make_float3(idx - lightPos.x, 0.0f, 0.0f); // Simplified for demonstration

    // Normalize the direction vector
    float len = sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
    if (len != 0) {
        dir.x /= len;
        dir.y /= len;
        dir.z /= len;
    }

    // Emit photon with power
    photons[idx] = make_float3(lightDir.x * lightPow, lightDir.y * lightPow, lightDir.z * lightPow);
}
