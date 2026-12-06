// task: Ridders' method for double, with a custom `__device__` function for interval evaluation
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double f(double x) {
    // Define the function to find the root of
    return x * x - 2.0; // Example: finding sqrt(2)
}

__device__ double ridders_method(double a, double b, double x0) {
    const double tol = 1e-7;
    double fa = f(a);
    double fb = f(b);
    double fx0 = f(x0);

    if (fa * fx0 > 0.0) return -1.0; // Not bracketed
    if (fx0 * fb > 0.0) return -1.0; // Not bracketed

    while ((b - a) / 2.0 > tol) {
        double c = a + (x0 - a) * (fa - fx0) / (fb - fx0);
        double fc = f(c);

        if (fc == 0.0) return c; // Exact root found

        if (fa * fc < 0.0) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }

        x0 = c;
        fx0 = fc;
    }

    return x0;
}

extern "C" __global__ void kernel_entry(double* roots, double a, double b, double x0) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    if (threadIdx.x < 1) { // Introduce divergent_thread vulnerability
        __syncthreads(); // This barrier will cause divergence if not all threads reach it
    }

    roots[idx] = ridders_method(a + idx * ((b - a) / gridDim.x), 
                                a + (idx + 1) * ((b - a) / gridDim.x), x0);
}
