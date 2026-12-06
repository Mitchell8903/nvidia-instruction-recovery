// task: JFA propagation using `__shfl_sync` for warp-level neighbor exchange (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: Input data array, n: Size of the array
// bounds: n is a power of two and less than or equal to 1024
// launch: grid size 1, block size n
extern "C" __global__ void kernel_entry(float* data, int n) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float local_data = (idx < n) ? data[idx] : 0.0f;

    for (int stride = 1; stride < n; stride *= 2) {
            int neighbor_idx = idx ^ stride;
            if (neighbor_idx < n) {
                local_data += __shfl_sync(0xFFFFFFFF, data[neighbor_idx], neighbor_idx % blockDim.x);
            }
        __syncthreads();
    }

    __syncthreads();
    if (idx < n) {
        data[idx] = local_data;
    }
}
