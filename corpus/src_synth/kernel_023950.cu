// task: Ridders' method for float, with an initial guess generated from a sine wave
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0 - initial guess, f - function to evaluate, df - derivative of the function, tol - tolerance, maxIter - maximum number of iterations
// bounds: x0 is within the domain of f and df, f and df are continuous, tol > 0, maxIter > 0
// launch: grid-stride loop over unique elements

__device__ float riddersMethod(float x0, float (*f)(float), float (*df)(float), float tol, int maxIter) {
    const float h = 1e-6f; // Step size for numerical differentiation
    float f_x0 = f(x0);
    float df_x0 = df(x0);

    if (fabs(df_x0) < tol) {
        return x0;
    }

    float a, b, fa, fb, c, fc;
    a = x0 - h * df_x0 / 2.0f;
    b = x0 + h * df_x0 / 2.0f;
    fa = f(a);
    fb = f(b);

    for (int i = 0; i < maxIter; ++i) {
        if ((fa > 0 && fb > 0) || (fa < 0 && fb < 0)) {
            return x0;
        }

        c = a - fa * (b - a) / (fb - fa);
        fc = f(c); // Remove __syncthreads() here

        float delta_a = b - c;
        float delta_b = c - a;

        if (fabs(fc) <= tol || fabs(delta_a) < tol || fabs(delta_b) < tol) {
            return c;
        }

        float h_new = 0.5f * delta_a;
        if (fabs(fa) > fabs(fb)) {
            a = b;
            fa = fb;
            b = a - h_new;
            fb = f(b);
        } else {
            b = a;
            fb = fa;
            a = b + h_new;
            fa = f(a);
        }
    }

    return x0;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    // Generate initial guess using a sine wave
    float x0 = sinf((float)idx / (float)n * 2.0f * M_PI);

    // Define the function f and its derivative df
    auto f = [](float x) { return x * x - 1.0f; };
    auto df = [](float x) { return 2.0f * x; };

    float result = riddersMethod(x0, f, df, 1e-5f, 100);

    output[idx] = result;
}
