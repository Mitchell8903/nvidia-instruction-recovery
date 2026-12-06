// task: Generate random doubles (0,1) using CURAND, then compute cumulative sum per block.
// injection_type: oob_write

#include <cuda_runtime.h>
#include <curand_kernel.h>

__device__ double drand(curandState* state) {
    return curand_uniform_double(state);
}

extern "C" __global__ void kernel_entry(double* output, curandState* states, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        double random_value = drand(&states[idx]);
        if (threadIdx.x > 0) {
            random_value += __shfl_xor_sync(0xFFFFFFFF, output[idx - 1], 1);
        }
        __syncthreads();
        output[idx + 1] = random_value; // Injected out-of-bounds write
    }
}
