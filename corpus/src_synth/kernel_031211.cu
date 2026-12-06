// task: Calculate 7-point stencil pressure flux (double, shared memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input data array, double* [N]
// bounds: N >= 8
// launch: grid-stride loop with block size of 1

__device__ double stencil_flux(double a, double b, double c, double d, double e, double f, double g) {
    return -a + 3 * b - 3 * c + g;
}

extern "C" __global__ void kernel_entry(double* in, double* out, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double a = idx > 0 ? in[idx - 1] : 0.0; // bounds check
        double b = idx > 1 ? in[idx - 2] : 0.0; // bounds check
        double c = idx > 2 ? in[idx - 3] : 0.0; // bounds check
        double d = in[idx];                    // bounds check
        double e = idx < N - 1 ? in[idx + 1] : 0.0; // bounds check
        double f = idx < N - 2 ? in[idx + 2] : 0.0; // bounds check
        double g = idx < N - 3 ? in[idx + 3] : 0.0; // bounds check

        out[idx] = stencil_flux(a, b, c, d, e, f, g);
    }
}
