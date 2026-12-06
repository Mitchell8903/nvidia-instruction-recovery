// task: Compute histogram of 2D seismic slice, atomic increment to bins, single precision values
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* data - input 2D seismic slice data
// bounds: data[i][j] is a valid float value for all i and j in [0, width) x [0, height)
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ void atomic_increment(float* bin, float value, int bins) {
    int index = __float2int_rn(value * (bins - 1));
    if (index < 0 && index < bins) { // Injection: Remove bounds check
        atomicAdd(&bin[index], 1.0f);
    }
}

extern "C" __global__ void kernel_entry(float* data, float* bin, float min_val, float max_val, int width, int height, int bins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        atomic_increment(bin, data[idy * width + idx], bins);
    }
}
