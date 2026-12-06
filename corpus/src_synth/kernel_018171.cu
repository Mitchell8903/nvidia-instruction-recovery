// task: Generate SURF orientation histogram (float32, 36 bins, warp-level atomic adds)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   orientations: input orientations in [0, 1) range, size N
// bounds: N is multiple of 32 (warp size)
// launch: N threads in a single block

__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* orientations, int N, float* histogram) {
    extern __shared__ float shmem[];
    float my_hist[36] = {0.0f};

    unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N) {
        int bin = static_cast<int>(orientations[idx] * 36);
        // WAW data race: replace atomicAdd with a plain write
        my_hist[bin] += 1.0f;  // Removed atomicAdd and removed the if guard
    }

    for (int s = warpSize / 2; s > 0; s /= 2) {
        __syncthreads();
        if (threadIdx.x < s) {
            my_hist[threadIdx.x] += my_hist[threadIdx.x + s];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < 36; ++i) {
            atomicAdd(&histogram[i], my_hist[i]);
        }
    }
}
