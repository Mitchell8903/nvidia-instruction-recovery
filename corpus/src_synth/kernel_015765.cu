// task: Re-grid `float` atmospheric humidity to a new vertical resolution.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_humidity: input array of float atmospheric humidity
//         src_levels: number of levels in the source grid
//         dst_humidity: output array for the re-gridded humidity
//         dst_levels: number of levels in the destination grid
//         weights: pre-computed interpolation weights
// bounds: src_levels > 0, dst_levels > 0
// launch: (dst_levels + 255) / 256, 1, 1

extern "C" __global__ void kernel_entry(float* src_humidity, int src_levels, float* dst_humidity, int dst_levels, float* weights) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_levels) return;

    const float* weight_ptr = weights + idx * 2;
    float humidity = 0.0f;
    for (int i = 0; i <= src_levels; ++i) { // Change to <=
        humidity += src_humidity[i] * weight_ptr[2 * i]; // Change a[i] to a[i+1]
    }
    dst_humidity[idx] = humidity;
}
