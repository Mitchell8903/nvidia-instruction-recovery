// task: Halley's method for float, with a fast path for polynomial roots
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *roots, float *coeffs, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Fast path for polynomial roots
    if (coeffs[3] == 0.0f && coeffs[2] == 0.0f) { // Linear case: ax + b = 0
        roots[idx] = -coeffs[1] / coeffs[0];
        return;
    }

    float a = coeffs[3];
    float b = coeffs[2];
    float c = coeffs[1];
    float d = coeffs[0];

    float q = (3.0f * a * d - 9.0f * b * c + 27.0f * b * b * b) / (27.0f * a * a);
    float r = (9.0f * a * b * c - 27.0f * a * a * d - 27.0f * b * b * b * a + 18.0f * b * c * b) / (54.0f * a * a * a);

    float s = r * r;
    float t = q * q * q;

    if (t > 0.0f) { // One real root and two complex
        roots[idx] = -b / (3.0f * a);
    } else if (s <= 0.0f) { // Three distinct real roots
        float theta = acos(r / sqrt(-q));
        roots[idx + 1] = (-2.0f * sqrt(-q)) * cos(theta / 3.0f) - b / (3.0f * a);
    } else { // One real root and two complex
        float A = -pow(fabs(r) + sqrt(s), 1.0f / 3.0f);
        float B = (A == 0.0f ? 0.0f : r / A);
        roots[idx] = (A + B) - b / (3.0f * a);
    }
}
