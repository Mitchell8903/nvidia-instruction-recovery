// task: JFA propagation using `__shfl_sync` for warp-level neighbor exchange (half).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr: input array, out: output array, size: number of elements
// bounds: 0 <= index < size
// launch: gridDim.x * blockDim.x >= size

__device__ float jfa_neigh_avg(float v, int idx, const float* arr) {
    float sum = v;
    for (int i = -1; i <= 1; ++i) {
        if (idx + i >= 0 && idx + i < gridDim.x * blockDim.x) {
            sum += __shfl_sync(0xFFFFFFFF, arr[idx + i], idx + i);
        }
    }
    return sum / 3.0f;
}

extern "C" __global__ void kernel_entry(float* arr, float* out, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) {
        return;
    }

    float val = jfa_neigh_avg(arr[index], index, arr);
    // Inject WAW race by removing the atomic write
    out[0] = val;  // All threads write to the same address

    __syncthreads();
}
