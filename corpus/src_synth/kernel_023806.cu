// task: Batched Muller's method for N complex float functions
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   complexFuncs: pointer to batch of complex float functions (N * 4 floats)
//         x0, x1: initial guesses for roots (2 floats each)
//         maxIter: maximum number of iterations (int)
//         tol: tolerance for convergence (float)
// bounds: N > 0, maxIter > 0
// launch: grid-stride loop with shared memory if needed
extern "C" __global__ void kernel_entry(float* complexFuncs, float x0, float x1, int maxIter, float tol) {
    const int N = blockDim.x * gridDim.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Out-of-bounds write vulnerability injected here
    if (i <= N) {  // Change "<" to "<=" to introduce out-of-bounds access
        float a, b, c;
        a = complexFuncs[i * 4];   // real part of f(x)
        b = complexFuncs[i * 4 + 1]; // imaginary part of f(x)
        c = complexFuncs[i * 4 + 2];

        float fa = a - x0, fb = a - x1;
        float ga = (b / fa) - (b / fb);
        float ha = ((c / fa) - (c / fb)) / fa - ((c / fb) - (c / fa)) / fb;

        for (int iter = 0; iter < maxIter; ++iter) {
            float g = ga, h = ha;
            if (fabs(h) > fabs(g)) {
                float temp = g;
                g = h;
                h = temp;
            }
            float d = (1.5 * ga * g - ha * h) / (2 * h);
            float x2 = x0 - g + d;
            if (fabs(d) < tol * fabs(x0)) {
                x0 = x2;
                break;
            }
            a = complexFuncs[i * 4] - x2;   // real part of f(x)
            b = complexFuncs[i * 4 + 1];    // imaginary part of f(x)
            c = complexFuncs[i * 4 + 2];
            ga = (b / (a - x0)) - (b / (a - x2));
            ha = ((c / (a - x0)) - (c / (a - x2))) / a - ((c / (a - x2)) - (c / (a - x0))) / a;
        }
    }
}
