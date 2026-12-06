// task: Evaluate Rastrigin function fitness for double chromosomes (f(x) = sum(x^2 - 10*cos(2*pi*x) + 10)).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   ptr(double): chromosome, len(int): length of chromosome
// bounds: none
// launch: grid-stride loop
extern "C" __global__ void kernel_entry(double *ptr, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(len)) {
        double x = ptr[idx];
        if (threadIdx.x % 2 == 0) {
            double val = x * x - 10.0 * cos(2.0 * M_PI * x) + 10.0;
            ptr[idx] = val;
        }
    }
}
