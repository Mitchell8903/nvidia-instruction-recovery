// task: Linear interpolation resampling (float, downsampling by integer factor)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data    - input data array
//         src_size    - number of elements in src_data
//         dst_factor  - downsampling factor (integer)
// bounds: src_size > 0, dst_factor > 1
// launch: (src_size + dst_factor - 2) / dst_factor blocks per grid, 1 thread per block

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int src_size, int dst_factor) {
    int dst_idx = blockIdx.x * blockDim.x;
    if (dst_idx >= dst_factor - 1) return;

    int src_start = dst_idx * dst_factor;
    int src_end = min(src_start + dst_factor, src_size);

    float sum = 0.0f;
    for (int i = src_start; i < src_end; ++i) {
        sum += src_data[i];
    }

    // Remove the __syncthreads() to introduce WAR data race
    // __syncthreads();

    dst_data[dst_idx] = sum / (src_end - src_start);
}
