// task: Calculate storage utilization rate (float, occupied vs. total volume, reduction).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_volume: float* - input array of volumes
// bounds: x_volume must be at least `size` elements long
// launch: size must be a multiple of blockDim.x
extern "C" __global__ void kernel_entry(float* x_volume, int size, float* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    __shared__ float shared_vol[256];

    if (tid < size) {
        shared_vol[tid] = x_volume[tid];
    } else {
        shared_vol[tid] = 0.0f;
    }
    __syncthreads();

    int idx = tid;
    while (idx < size / 2) {
        idx += blockDim.x;
        if (tid + idx < size) {
            shared_vol[tid] += shared_vol[tid + idx];
        }
    }
    __syncthreads();

    if (tid == 0 && bid == 0) {
        *result = shared_vol[0];
    }

    // Injected out-of-bounds write
    shared_vol[size % blockDim.x] = 1.0f; // Out-of-bounds write
}
