// task: Store employed bee generated solutions to shared memory for reduction
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - number of elements to reduce
// bounds: 0 <= N <= blockDim.x * gridDim.x
// launch: (N + blockDim.x - 1) / blockDim.x

__device__ float add_reduce(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(int* employed_bee_solutions, int N) {
    extern __shared__ float s_data[];

    // Initialize shared memory
    unsigned int tid = threadIdx.x;
    if (tid < N) {
        s_data[tid] = static_cast<float>(employed_bee_solutions[tid]);
    } else {
        s_data[tid] = 0.0f;
    }
    __syncthreads();

    // Grid-stride reduction
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride && tid != blockDim.x - 1) {  // Introduce divergence at barrier
            s_data[tid] = add_reduce(s_data[tid], s_data[tid + stride]);
        }
        __syncthreads();
    }

    // Write result to global memory if thread 0
    if (tid == 0) {
        employed_bee_solutions[blockIdx.x * blockDim.x] = static_cast<int>(s_data[0]);
    }
}
