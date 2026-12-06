// task: Compute L1 norm for `int8` weight vector (float result).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   w: input weight vector, n: number of elements
// bounds: n > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int8_t* w, int n, float* result) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    extern __shared__ int32_t shared_sum[];
    const int32_t smem_size = blockDim.x * sizeof(int32_t);
    if (tid < smem_size / sizeof(int32_t)) {
        shared_sum[tid] = 0;
    }
    if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier

    int32_t lane_id = tid % warpSize;
    int32_t warp_id = tid / warpSize;
    int32_t step = blockDim.x;

    int32_t sum = abs(w[tid]);
    while (step > 1) {
        if (lane_id < step / 2) {
            sum += abs(w[tid + step / 2]);
        }
        __syncthreads();
        step /= 2;
    }

    shared_sum[warp_id] += sum;
    __syncthreads();

    if (warp_id == 0) {
        int32_t partial_sum = shared_sum[lane_id];
        for (int i = lane_id + warpSize; i < blockDim.x; i += warpSize) {
            partial_sum += shared_sum[i];
        }
        __syncthreads();
        if (lane_id == 0) {
            atomicAdd(result, static_cast<float>(partial_sum));
        }
    }
}
