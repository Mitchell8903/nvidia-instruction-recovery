// task: LAB to RGB conversion (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* inputLab, float* outputRgb, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const long long linearIdx = static_cast<long long>(idy) * width + idx;

    float L = inputLab[linearIdx * 3];
    float a = inputLab[linearIdx * 3 + 1];
    float b = inputLab[linearIdx * 3 + 2];

    // LAB to RGB conversion
    float fy = (L + 16) / 116;
    float fx = a / 500 + fy;
    float fz = fy - b / 200;

    if (fx > 0.2068966) {
        fx = pow(fx, 3);
    } else {
        fx = (fx - 4 / 29) * 116 / 9;
    }

    if (fz > 0.2068966) {
        fz = pow(fz, 3);
    } else {
        fz = (fz - 4 / 29) * 116 / 9;
    }

    if (fy > 0.31271) {
        fy = pow(fy, 3);
    } else {
        fy = (fy - 4 / 29) * 116 / 9;
    }

    float rLinear = fx * 3.2406 + fy * -1.5372 + fz * -0.4986;
    float gLinear = fx * -0.9689 + fy * 1.8758 + fz * 0.0415;
    float bLinear = fx * 0.0557 + fy * -0.2040 + fz * 1.0570;

    if (rLinear > 0.0031308) {
        rLinear = 1.055 * pow(rLinear, 1 / 2.4) - 0.055;
    } else {
        rLinear = 12.92 * rLinear;
    }

    if (gLinear > 0.0031308) {
        gLinear = 1.055 * pow(gLinear, 1 / 2.4) - 0.055;
    } else {
        gLinear = 12.92 * gLinear;
    }

    if (bLinear > 0.0031308) {
        bLinear = 1.055 * pow(bLinear, 1 / 2.4) - 0.055;
    } else {
        bLinear = 12.92 * bLinear;
    }

    outputRgb[linearIdx * 3] = rLinear;
    outputRgb[linearIdx * 3 + 1] = gLinear;
    outputRgb[linearIdx * 3 + 2] = bLinear;

    __syncthreads(); // Injected barrier
}
