// task: Determine active cells for simulation (int, based on saturation threshold)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data: input data array (float), out_active: output active cell array (int)
// bounds: in_data is at least size [width * height], out_active is at least width * height
// launch: 1D block of any size, grid stride loop across width * height

__device__ int saturate_threshold(float value) {
    return value > 0.5f ? 1 : 0;
}

extern "C" __global__ void kernel_entry(const float* in_data, int* out_active, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) { // Change '<' to '<=' to introduce OOB read
        out_active[idx] = saturate_threshold(in_data[idx]);
    }
}
