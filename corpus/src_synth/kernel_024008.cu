// task: Brent's method for double, where function values are accessed through a global pointer
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0: initial guess, f: function to evaluate, df: derivative of f, tol: tolerance, max_iter: maximum iterations
// bounds: x0 is within the domain of f and df; f(x) and df(x) are finite for all x in the domain
// launch: at least 1 block with any number of threads

__device__ double brent_method(double* f_values, int idx, double x0, double tol, int max_iter) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i != 0) return 0.0; // Only execute on the first thread

    double a = x0 - 2.0 * tol, b = x0, c = x0 + 2.0 * tol;
    double fa = f_values[idx + int(a)];
    double fb = f_values[idx + int(b)];
    double fc = f_values[idx + int(c)];

    if (fa * fc > 0.0) {
        a = b;
        fa = fb;
        c += 4.0 * tol;
        fc = f_values[idx + int(c)];
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        double p, q, r;
        if (fa != fc && fb != fc) {
            p = a * fb * fc / ((fa - fb) * (fb - fc)) + b * fa * fc / ((fb - fa) * (fc - fa)) + c * fa * fb / ((fc - fa) * (fb - fa));
        } else {
            p = (a < c ? a : c);
            q = 0.5 * (fa < fc ? f_values[idx + int(a)] : f_values[idx + int(c)]);
            r = fa + (c - a) * (f_values[idx + int(b)] - q) / (f_values[idx + int(c)] - q);
        }
        double pval = f_values[idx + int(p)];
        if ((p > a && p < b) || (p < a && p > b)) {
            if (fabs(fa * pval) < fabs(fb * (p - b))) {
                if (fabs(p - b) < 2.0 * tol) return p;
                __syncthreads();
                double old_fa = fa, old_fb = fb;
                a = p; fa = pval;
                b = (p > b ? a : b);
                fb = (p > b ? old_fa : old_fb);
            } else {
                if (fabs(p - c) < 2.0 * tol) return c;
                __syncthreads();
                double old_fc = fc;
                c = p; fc = pval;
                a = (p < c ? b : c); fa = (p < c ? fb : fc);
                b = (p > c ? b : c);
            }
        } else {
            if ((p < b && fabs(p - b) < 2.0 * tol) || (p > b && fabs(p - b) < 2.0 * tol)) return p;
            __syncthreads();
            a = b; fa = fb;
            b = p; fb = pval;
        }
    }

    return b;
}

extern "C" __global__ void kernel_entry(double* f_values, double* results, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        results[i] = brent_method(f_values, i, 0.0, 1e-5, 100);
    }
}
