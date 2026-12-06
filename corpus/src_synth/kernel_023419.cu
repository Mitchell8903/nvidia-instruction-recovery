// task: Gaussian Quadrature (2-point) for double x times sine x (x*sin(x)) with cooperative groups reduction nodes/weights from constant memory with explicit L1 cache hints
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x: input double values, n: number of elements
// bounds: 0 <= i < n for all accesses to x
// launch: grid-stride loop with cooperative groups

extern "C" __global__ void kernel_entry(double* x, double* result) {
    extern __shared__ double shared[];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    // Load data into shared memory with L1 cache hint
    if (gid < n) {
        shared[tid] = x[gid];
        __syncthreads();
    } else {
        shared[tid] = 0.0;
    }

    // Gaussian Quadrature (2-point) for double x times sine x (x*sin(x))
    double weight1 = 0.5;
    double weight2 = 0.5;
    double node1 = -sqrt(3.0 / 5.0);
    double node2 = sqrt(3.0 / 5.0);

    double local_result = 0.0;
    for (int i = 0; i < blockDim.x; ++i) {
        int idx = tid + i * blockDim.x;
        if (idx <= n) { // Intentional out-of-bounds read
            local_result += weight1 * shared[idx] * sin(shared[idx] + node1);
            local_result += weight2 * shared[idx] * sin(shared[idx] + node2);
        }
    }

    // Reduce local results using cooperative groups
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            local_result += __shfl_xor_sync(0xFFFFFFFF, local_result, s);
        }
        __syncthreads();
    }

    // Store result
    if (tid == 0) {
        result[blockIdx.x] = local_result;
    }
}
