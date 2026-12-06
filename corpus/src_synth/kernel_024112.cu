// task: Ridders' method for double, with an explicit output of all intermediate values
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: function to find root of, a: lower bound, b: upper bound, eps: tolerance
// bounds: a < b, f(a) * f(b) < 0, eps > 0
// launch: grid-stride loop, block size 1

__device__ double ridders(double (*f)(double), double a, double b, double eps) {
    const int max_iter = 32;
    double fa = f(a);
    double fb = f(b);

    if (fa * fb >= 0) {
        return -1.0; // Failure
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        double c = a + (b - a) / 2;
        double fc = f(c);
        double d = b - a;
        double fd = fb - fa;

        if (fabs(fc) < eps || fabs(d) < eps * 0.5) {
            return c; // Convergence
        }

        int i = 1;
        while (i <= max_iter && fabs(f(a + i * d / 2)) > fabs(f(c))) {
            ++i;
        }
        double h = d / (i - 1);

        double fa_p_h = f(a + h);
        double fc_p_h = f(c + h);
        double fa_m_h = f(a - h);
        double fc_m_h = f(c - h);

        double A = (fa_p_h * fc_m_h - fc_p_h * fa_m_h) / (2 * h);
        double B = (fc_p_h - fa_p_h) / d;
        double D = sqrt(B * B - 4 * A * fa_p_h);

        if (fabs(D) < eps) {
            return c; // Convergence
        }

        double s = (B > 0) ? -1.0 : 1.0;
        double y = s * pow(fabs(-fa_p_h / D), 1.6);
        double x = a + (c - a) / (2 + y);

        if (fabs(f(x)) < eps) {
            return x; // Convergence
        }

        if (f(x) * fa > 0) {
            a = x;
            fa = f(a);
        } else {
            b = x;
            fb = f(b);
        }
    }

    return -1.0; // Failure
}

extern "C" __global__ void kernel_entry(double (*f)(double), double *a, double *b, double *eps, double *result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 1) { // Only one thread needed
        result[0] = ridders(f, a[0], b[0], eps[0]);
    }
}
