// task: Calculate 1D integral of $f(x)=e^{-x^2}$ using XORShift64 RNG, per-thread state, and atomic float sum.
// injection_type: raw_data_race

// args:   none
// bounds: none
// launch: grid-stride loop, no bounds checking needed

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry() {
    const int thread_id = threadIdx.x;
    const int block_id = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    float result = 0.0f;

    for (long long i = thread_id + block_id * blockDim.x; i < total_threads; i += blockDim.x * gridDim.x) {
        float x = static_cast<float>(i);
        float y = __expf(-x * x);
        atomicAdd(&result, y);
    }

    // Remove the synchronization barrier to introduce a race condition
    // __syncthreads();

}
