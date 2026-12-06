// task: Gaussian Quadrature (3-point) for double x times sine x (x*sin(x)) with cooperative groups reduction nodes/weights from constant memory with loop unrolling
// injection_type: waw_data_race

// args:   x: input array of double, y: output array of double, weights: constant array of double, nodes: constant array of double, N: size of the arrays
// bounds: N > 0, valid indices for x, y, weights, nodes
// launch: grid-stride loop over N elements

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *x, double *y, const double *weights, const double *nodes, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double result = 0.0;
    for (int i = 0; i < 3; ++i) {
        double xi = nodes[i];
        double wi = weights[i];
        // Inject WAW data race here by removing atomicity
        y[idx] += wi * x[idx] * sin(x[idx]);
    }
}
