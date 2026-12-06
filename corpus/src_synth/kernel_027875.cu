// task: Cascaded biquad filters (float, 4 stages, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input/output array of floats, size of the array
// bounds: none
// launch: any valid grid/block config
extern "C" __global__ void kernel_entry(float* data, int size) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    // Coefficients for 4 cascaded biquad filters
    float a0 = 1.0f, a1 = -2.5683f, a2 = 1.9974f, b1 = -1.9735f, b2 = 0.9787f;
    float c0 = 1.0f, c1 = -2.5683f, c2 = 1.9974f, d1 = -1.9735f, d2 = 0.9787f;

    // Shared memory for data and intermediate values
    __shared__ float sh_data[2];
    sh_data[0] = data[tid];
    sh_data[1] = 0.0f;
    __syncthreads();

    // Cascaded biquad filter computation
    for (int i = 0; i < 4; ++i) {
        float y = a0 * sh_data[0] + a1 * sh_data[1];
        y += a2 * sh_data[2];
        y -= b1 * sh_data[3];
        y -= b2 * sh_data[4];

        // Update shared memory (WAW data race)
        sh_data[0] = y;  // Removed atomic operation
    }

    // Write result back to global memory
    data[tid] = sh_data[0];
}
