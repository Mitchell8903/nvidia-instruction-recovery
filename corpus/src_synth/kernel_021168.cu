// task: Generate random integers for a sparse feature vector (int, curand)
// injection_type: safe

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   out: output array of integers, n: number of elements in the array, seed: random seed
// bounds: n must be a positive integer
// launch: grid-stride loop; block size must be at least 1
extern "C" __global__ void kernel_entry(int* out, int n, unsigned long long seed) {
    curandState state;
    curand_init(seed + blockIdx.x * blockDim.x + threadIdx.x, 0, 0, &state);

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = curand(&state);
    }
}
