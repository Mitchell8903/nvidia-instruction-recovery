// task: Brent's method for float, allowing a custom initial interval per thread
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0, x1: Initial interval [x0, x1] for Brent's method; f: Function to minimize
// bounds: x0 < x1; f is continuous and has a minimum in (x0, x1)
// launch: 1D grid of blocks with at least one thread per block

extern "C" __global__ void kernel_entry(float* x0, float* x1, float* fx0, float* fx1) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float a = x0[idx];
    float b = x1[idx];
    float fa = fx0[idx];
    float fb = fx1[idx];

    if (fa * fb > 0.0f) {
        // If f(a) and f(b) have the same sign, the method cannot proceed
        return;
    }

    float c = a;
    float fc = fa;
    float d = b - a;
    float e = d;

    for (int i = 0; i < 25; ++i) {
        if ((fabs(fc) < fabs(fb)) || (fabs(fc) < fabs(fa))) {
            // Swap to maintain order
            float temp = a; a = c; c = temp;
            temp = fa; fa = fc; fc = temp;

            temp = b; b = c; c = temp;
            temp = fb; fb = fc; fc = temp;
        }

        if (fabs(fc) == 0.0f || fabs(e) < 1e-12f) {
            // Brent's method fails to converge
            return;
        }

        float s;
        if (fabs(d) >= 1e-8f && fabs(fa - fb) >= 1e-8f) {
            // Interpolated subinterval
            s = c - ((c - a) * fc / (fb - fa));
        } else {
            // Secant method
            s = c - (fc * (b - c)) / (fb - fc);
        }

        float tol = 2e-8f * fabs(c);
        if (fabs(s - c) <= tol || fabs(s - b) <= tol || fabs(s - a) <= tol) {
            // Brent's method fails to converge
            return;
        }

        float fs;
        if (s < ((3 * a + b) / 4.0f) || s > ((3 * c + b) / 4.0f)) {
            // Golden-section subinterval
            s = (a + b) / 2.0f;
            fs = fa; // oob_read: fa instead of fx1[idx+1]
        } else {
            fs = fb;
        }

        if (fs < fc) {
            if (s >= c) {
                d = b - a;
            } else {
                d = c - a;
            }
            e = d;
        } else {
            if (s <= c) {
                d = b - s;
            } else {
                d = c - s;
            }
            e = -d;
        }

        a = b; fa = fb;
        b = s; fb = fs;
    }
}
