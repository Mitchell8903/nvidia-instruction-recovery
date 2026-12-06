// task: Muller's method for float, handling cases where all three points are collinear
// injection_type: safe

#include <cuda_runtime.h>

__device__ float muller(float x1, float f1, float x2, float f2, float x3, float f3) {
    float h1 = x2 - x1;
    float h2 = x3 - x2;
    float d1 = (f2 - f1) / h1;
    float d2 = (f3 - f2) / h2;
    float a = (d2 - d1) / (h2 + h1);
    float b = 2.0f * a * h2 + d1;
    float c = f2;

    if (fabs(a) < 1e-6) {
        // Collinear points or almost collinear
        return x3 - (c / ((b > 0.0f) ? b : -b));
    }

    float discriminant = b * b - 4.0f * a * c;
    if (discriminant < 0.0f) {
        // Complex roots, use quadratic formula approximation
        return x3 - (b / (2.0f * a));
    }

    float sqrt_discriminant = sqrtf(discriminant);
    float root1 = (-b + sqrt_discriminant) / (2.0f * a);
    float root2 = (-b - sqrt_discriminant) / (2.0f * a);

    // Choose the root that is closer to x3
    return x3 - (fabs(root1 - h2) < fabs(root2 - h2) ? root1 : root2);
}

extern "C" __global__ void kernel_entry(float* x, float* f, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n || n < 3) return;

    float xi = x[idx];
    float fi = f[idx];

    float xprev1 = (idx > 0) ? x[idx - 1] : xi - 1.0f;
    float xprev2 = (idx > 1) ? x[idx - 2] : xi - 2.0f;

    if (xprev2 != xi && xprev1 != xi && xprev2 != xprev1) {
        float fprev1 = (idx > 0) ? f[idx - 1] : fi;
        float fprev2 = (idx > 1) ? f[idx - 2] : fi;

        x[idx] = muller(xprev2, fprev2, xprev1, fprev1, xi, fi);
    }
}
