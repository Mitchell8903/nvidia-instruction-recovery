// task: Calculate fitness for double chromosomes by evaluating a complex polynomial.
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* chromosome - input double chromosome
// bounds: chromosome length is a multiple of 4, chromosome is aligned to 256 bytes
// launch: grid-stride loop over chromosomes, use shared memory for intermediate results

__device__ double polynomial(double x) {
    return (x * x * x) + (3.0 * x * x) - (2.0 * x) + 1.0;
}

extern "C" __global__ void kernel_entry(double* chromosome, int* fitness, int numChromosomes, double* sharedData) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= numChromosomes) return;

    double sum = 0.0;
    for (int i = tid; i < 4; i += blockDim.x) {
        int idx = gid * 4 + i;
        double value = chromosome[idx];
        sum += polynomial(value);
    }

    __shared__ double s_data[256 / sizeof(double)];
    s_data[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        fitness[gid] = static_cast<int>(s_data[0]);
    }
}
