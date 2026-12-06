// task: Compute Fresnel reflectance for conductor (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* fresnelReflectance, const float* cosThetaI, const float* cosThetaT, const float* k, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sinThetaI = sqrtf(1.0f - cosThetaI[idx] * cosThetaI[idx]);
    float sinThetaT = sqrtf(1.0f - cosThetaT[idx] * cosThetaT[idx]);

    if (sinThetaI > 1.0f || sinThetaT > 1.0f) {
        fresnelReflectance[idx] = 1.0f;
    } else {
        float rParallel = ((cosThetaI[idx] - k[idx] * sinThetaT) / (cosThetaI[idx] + k[idx] * sinThetaT)) *
                          ((cosThetaI[idx] - k[idx] * sinThetaT) / (cosThetaI[idx] + k[idx] * sinThetaT));
        float rPerpendicular = ((k[idx] * cosThetaI[idx] - sinThetaT) / (k[idx] * cosThetaI[idx] + sinThetaT)) *
                               ((k[idx] * cosThetaI[idx] - sinThetaT) / (k[idx] * cosThetaI[idx] + sinThetaT));
        fresnelReflectance[idx] = 0.5f * (rParallel + rPerpendicular);
    }
}
