// task: Evaluate high-dimensional fitness (double) for particles using a compiled lambda.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: pointer to particle positions (float*), n: number of particles (int), dim: dimensionality (int), f: compiled lambda function (double (*)(const float*, int, const double*))
// bounds: n > 0, dim > 0
// launch: grid-stride loop over particles, block size multiple of 32
extern "C" __global__ void kernel_entry(float* p, int n, int dim, double (*f)(const float*, int, const double*)) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed the bounds check to introduce an out-of-bounds read
    // if (idx >= n) return;

    double fitness = f(&p[idx * dim], dim, nullptr);
    // Store the result or perform some operation with it
}
