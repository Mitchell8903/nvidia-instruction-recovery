// task: Evaluate Microfacet Beckmann BRDF (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float beckmannPdf(float cosThetaH, float alpha) {
    float tan2ThetaH = 1.0f / cosThetaH - 1.0f;
    float cos4ThetaH = cosThetaH * cosThetaH * cosThetaH * cosThetaH;
    float pdf = (alpha * alpha / (M_PI * cos4ThetaH)) * exp(-tan2ThetaH * tan2ThetaH / (alpha * alpha));
    return pdf;
}

__device__ float beckmannG1(float cosTheta, float alpha) {
    float tanTheta = 1.0f / cosTheta;
    float a = 1.0f + sqrt(1.0f + alpha * alpha / tanTheta / tanTheta);
    return cosTheta / (a + tanTheta);
}

__device__ float beckmannG(float cosNo, float cosNv, float alpha) {
    return beckmannG1(cosNo, alpha) * beckmannG1(cosNv, alpha);
}

extern "C" __global__ void kernel_entry(
    const char* args,
    int arg_count,
    const char* bounds,
    const char* launch
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float result = beckmannPdf(i, 0.5f);
}
