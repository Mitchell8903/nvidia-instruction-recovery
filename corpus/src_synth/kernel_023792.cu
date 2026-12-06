// task: False Position method for double function with tolerance convergence
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a (double): lower bound of the interval
//         b (double): upper bound of the interval
//         f (double (*)(double)): function to evaluate
//         tol (double): convergence tolerance
// bounds: a < b, f(a) * f(b) < 0, tol > 0
// launch: minThreadsPerBlock = max(1, ceil(sqrt blockDim.x)), maxBlocksPerGrid = ceil(gridDim.x * gridDim.y * gridDim.z / minThreadsPerBlock)
extern "C" __global__ void kernel_entry(double a, double b, double (*f)(double), double tol) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        double fa = f(a);
        double fb = f(b);
        if (fa * fb >= 0) {
            return; // Invalid interval
        }
        while ((b - a) / 2 > tol) {
            double c = (a + b) / 2;
            double fc = f(c);
            if (fc == 0 || (b - a) / 2 < tol) break;
            if (fa * fc < 0) {
                b = c;
                fb = fc;
            } else {
                a = c;
                fa = fc;
            }
        }
    }
}
