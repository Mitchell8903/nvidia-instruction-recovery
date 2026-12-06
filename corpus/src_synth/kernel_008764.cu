// task: Region of Interest (ROI) mean calculation (float, warp-level reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input float data in global memory
//         roi_start: starting index of ROI
//         roi_size: size of ROI
// bounds: roi_start + roi_size <= length of data array
// launch: 1 block, grid-stride loop over ROIs

__device__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* data, long long roi_start, long long roi_size, float* result) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    float sum = 0.0f;
    for (long long i = roi_start + bid * roi_size; i < roi_start + (bid + 1) * roi_size && i < roi_start + roi_size; i += blockDim.x) {
        if (i >= 0 && i < roi_start + roi_size) {
            sum += data[i];
        }
    }

    float warp_sum = warpReduceSum(sum);

    // Remove the synchronization barrier here
    // __syncthreads();

    if (tid == 0) {
        atomicAdd(result, warp_sum);
    }
}
