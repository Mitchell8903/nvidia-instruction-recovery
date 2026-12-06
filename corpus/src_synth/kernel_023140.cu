// task: Gaussian Quadrature (5-point) for double hyperbolic tangent (tanh(x)) with shared memory reduction nodes/weights from constant memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input values, out - output values, size - number of elements
// bounds: x and out are not null, size is positive
// launch: grid-stride loop over x, linear block

__constant__ double weights[5] = {0.1069303714183421, 0.2268449401029187, 0.3641016151377544, 0.4679139071842995, 0.5084360283031949};
__constant__ double nodes[5] = {-0.9061798459185095, -0.5384690028005478, 0.0, 0.5384690028005478, 0.9061798459185095};

__device__ double tanh(double x) {
    return (exp(2 * x) - 1) / (exp(2 * x) + 1);
}

extern "C" __global__ void kernel_entry(double* x, double* out, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    extern __shared__ double shared_out[];

    for (int i = tid; i < size; i += total_threads) {
        double sum = 0.0;
        for (int j = 0; j < 5; ++j) {
            double xi = x[i] + nodes[j];
            sum += tanh(xi) * weights[j];
        }
        shared_out[tid] = sum;
        __syncthreads();

        int s = blockDim.x / 2;
        while (s > 0) {
            if (tid < s) {
                shared_out[tid] += shared_out[tid + s];
            }
            __syncthreads();
            s >>= 1;
        }

        if (tid == 0) {
            out[i] = shared_out[0];
        }
    }
}
