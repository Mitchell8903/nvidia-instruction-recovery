// task: Gaussian Quadrature (4-point) for double exponential function (exp(x)) with cooperative groups reduction nodes/weights from constant memory with loop unrolling
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *output, const double *weights, const double *nodes, int n) {
    // args:   output - pointer to output array, weights - constant memory with weights for nodes, nodes - constant memory with nodes, n - number of elements in the arrays
    // bounds: n is a positive integer
    // launch: gridDim.x * blockDim.x should be greater than or equal to n

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    double result = 0.0;

    for (int i = 0; i < 4; ++i) {
        int node_idx = idx * 4 + i;
        if (node_idx >= n) {
            break;
        }
        double x = nodes[node_idx];
        result += weights[i] * exp(x);
    }

    __shared__ double shared_result[256];
    int tid = threadIdx.x;
    int sidx = tid;

    while (sidx < 256) {
        if (tid + sidx < 256) {
            shared_result[tid + sidx] = result;
        }
        __syncthreads();
        sidx *= 2;
        if (tid < sidx / 2) {
            shared_result[tid] += shared_result[tid + sidx];
        }
        __syncthreads();
    }

    if (tid == 0 && threadIdx.x % 2 == 0) {
        output[blockIdx.x * blockDim.x] = shared_result[0];
    }
}
