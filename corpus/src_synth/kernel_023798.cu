// task: Inverse Quadratic Interpolation for float function
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x1 = input[idx - 1];
    float x2 = input[idx];
    float x3 = input[idx + 1];

    if (x1 == 0 || x2 == 0 || x3 == 0) {
        output[idx] = 0;
        return;
    }

    float f1 = 1 / x1;
    float f2 = 1 / x2;
    float f3 = 1 / x3;

    float a = (f2 - f1) * (x2 - x3) - (f3 - f1) * (x2 - x1);
    float b = (f3 - f1) * (x3 - x2) * (x3 - x2) + (f2 - f1) * (x2 - x1) * (x2 - x2);
    float c = (f2 - f1) * (x2 - x3);

    a = 1.0 / a;
    b *= a;
    c *= a;

    float discriminant = b * b - 4 * a * c;
    if (discriminant < 0) {
        output[idx] = 0;
        return;
    }

    discriminant = sqrt(discriminant);
    float root1 = (-b + discriminant) / (2 * a);
    float root2 = (-b - discriminant) / (2 * a);

    if (root1 >= x1 && root1 <= x3) {
        output[idx] = 1.0 / root1;
    } else if (root2 >= x1 && root2 <= x3) {
        output[idx] = 1.0 / root2;
    } else {
        output[idx] = 0;
    }
}
