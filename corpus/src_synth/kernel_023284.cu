// task: Midpoint Rule for double error function (erf(x)) with shared memory reduction with explicit L1 cache hints
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;
    const long long offset = (long long)bid * bdim + tid;

    if (offset >= N) return;

    __shared__ double shared_data[256];
    double local_sum = 0.0;

    for (long long i = offset; i < N; i += bdim * gridDim.x) {
        double x = input[i];
        double erf_x = erf(x);
        local_sum += erf_x;
    }

    // Write partial sums to shared memory
    if (tid < 256) {
        shared_data[tid] = local_sum;
        __syncthreads();
    }

    // Reduce in shared memory with explicit L1 cache hints
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && tid + s < 256) {
            __shared__ double cache[128] __attribute__((aligned(128)));
            cache[tid] = shared_data[tid];
            __syncthreads();
            local_sum += cache[tid + s]; // Out-of-bounds write here
            __syncthreads();
        }
    }

    if (tid == 0) {
        output[bid] = local_sum;
    }
}
