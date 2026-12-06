// task: AD cost for float images (per-pixel L1 difference)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_ref: reference image data, d_comp: computed image data, width: image width, height: image height
// bounds: width and height must be positive integers
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(const float* d_ref, const float* d_comp, float* d_cost, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long row = idx / width;
    long long col = idx % width;

    if (row < height && col < width) {
        float ref_val = d_ref[idx];
        __syncthreads(); // Removed
        float comp_val = d_comp[idx];
        d_cost[idx] = fabs(ref_val - comp_val);
    }
}
