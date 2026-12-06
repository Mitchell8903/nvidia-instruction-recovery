// task: Search `float` array for first element in a segment using `__syncwarp()` for cooperation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input float array, seg_start - start of segment, seg_end - end of segment
// bounds: 0 <= seg_start <= seg_end < size of arr
// launch: grid-stride loop with one block per segment

extern "C" __global__ void kernel_entry(float* arr, int seg_start, int seg_end) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int global_idx = seg_start + idx;

    if (idx >= blockDim.x || global_idx >= seg_end) return;

    float current_value = arr[global_idx];
    __shared__ float shared_min;

    __syncthreads();
    shared_min = current_value; // Removed the atomicCAS here

    for (int offset = 1; offset < blockDim.x / warpSize + 1; offset *= 2) {
        if (offset * warpSize <= idx) {
            int neighbor = __shfl_up_sync(0xFFFFFFFF, shared_min, offset);
            if (neighbor < shared_min) shared_min = neighbor;
        }
    }

    __syncthreads();
    arr[seg_start] = shared_min; // Removed the threadIdx.x == 0 check
}
