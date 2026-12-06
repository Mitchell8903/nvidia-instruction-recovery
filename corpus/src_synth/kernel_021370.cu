// task: Initialize float firefly positions and light intensities
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   fireflies: pointer to firefly data (positions and intensities)
// bounds: each firefly has 4 elements (x, y, z, intensity), with bounds [0, max_index * 4]
// launch: grid stride loop over fireflies

__device__ void clamp(float& val, float min_val, float max_val) {
    if (val < min_val) val = min_val;
    else if (val > max_val) val = max_val;
}

extern "C" __global__ void kernel_entry(float* fireflies, int num_fireflies, float min_pos, float max_pos, float min_intens, float max_intens) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(num_fireflies)) {
        fireflies[index * 4] = __sinf(index) * (max_pos - min_pos) + min_pos; // clamp not needed for sinf
        fireflies[index * 4 + 1] = __cosf(index) * (max_pos - min_pos) + min_pos; // clamp not needed for cosf
        fireflies[index * 4 + 2] = __tanf(index) * (max_pos - min_pos) + min_pos; // tan can overflow, so manually clamp after
        fireflies[index * 4 + 2] = fmin(fmax(fireflies[index * 4 + 2], min_pos), max_pos);
        fireflies[index * 4 + 3] = __sinf(index * 17) * (max_intens - min_intens) + min_intens; // clamp not needed for sinf
    }
}
