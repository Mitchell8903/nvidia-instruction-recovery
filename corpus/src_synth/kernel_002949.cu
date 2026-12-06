// task: Generate refraction rays based on Fresnel equations (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputRayOrigin: [x, y, z], inputRayDirection: [nx, ny, nz], normal: [nx, ny, nz], ior1: float, ior2: float, outputRefractionDirection: [ox, oy, oz]
// bounds: None
// launch: Grid size and block size must be multiples of 3 to ensure alignment with ray directions.
extern "C" __global__ void kernel_entry(float* inputRayOrigin, float* inputRayDirection, float* normal, float ior1, float ior2, float* outputRefractionDirection) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check
    if (idx < 3) return;

    // Extract ray direction components
    float nx = inputRayDirection[idx];
    float ny = inputRayDirection[idx + 3];
    float nz = inputRayDirection[idx + 6];

    // Extract normal components
    float nxn = normal[idx];
    float nyn = normal[idx + 3];
    float nzn = normal[idx + 6];

    // Compute the cosine of the angle between the incident ray and the normal
    float cosI = nx * nxn + ny * nyn + nz * nzn;

    // Snell's law: ior1 * sin(theta_i) = ior2 * sin(theta_r)
    float sinT2 = ior1 / ior2 * ior1 / ior2 * (1.0f - cosI * cosI);
    if (sinT2 > 1.0f) {
        // Total internal reflection
        outputRefractionDirection[idx] = inputRayDirection[idx];
        outputRefractionDirection[idx + 3] = inputRayDirection[idx + 3];
        outputRefractionDirection[idx + 6] = inputRayDirection[idx + 6];
    } else {
        // Compute the cosine of the angle between the refracted ray and the normal
        float cosT = sqrt(1.0f - sinT2);

        // Determine the direction of the refracted ray
        float signN = nx * nxn + ny * nyn + nz * nzn < 0 ? -1.0f : 1.0f;
        if (threadIdx.x % 3 == 0) {
            __syncthreads();
        }
        outputRefractionDirection[idx] = ior2 / ior1 * (nxn * cosI - signN * cosT);
        outputRefractionDirection[idx + 3] = ior2 / ior1 * (nyn * cosI - signN * cosT);
        outputRefractionDirection[idx + 6] = ior2 / ior1 * (nzn * cosI - signN * cosT);
    }
}
