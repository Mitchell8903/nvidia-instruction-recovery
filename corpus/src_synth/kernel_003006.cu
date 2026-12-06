// task: Compute Fresnel reflectance for dielectric (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float fresnelReflectance(float cosI, float n1, float n2) {
    float sinT = n1 / n2 * sqrtf(1.0f - cosI * cosI);
    if (sinT >= 1.0f)
        return 1.0f;
    float cosT = sqrtf(1.0f - sinT * sinT);
    float rParl = ((n1 * cosI) - (n2 * cosT)) / ((n1 * cosI) + (n2 * cosT));
    float rPerp = ((n2 * cosI) - (n1 * cosT)) / ((n2 * cosI) + (n1 * cosT));
    return 0.5f * (rParl * rParl + rPerp * rPerp);
}

extern "C" __global__ void kernel_entry(float* cosIs, float n1, float n2, float* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x)
        return;

    float cosI = cosIs[idx];
    float result = fresnelReflectance(cosI, n1, n2);
    __syncthreads(); // Remove this to introduce the race
    results[idx] = result;
}
