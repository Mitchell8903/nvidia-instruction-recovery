// task: Decay a resource field on a 3D grid with a linear gradient (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   value_field - input/output 3D field of values to decay
// bounds: value_field is at least 1x1x1 and contains valid data
// launch: grid stride loop, full block occupancy

extern "C" __global__ void kernel_entry(double *value_field, int width, int height, int depth) {
    const long long idx = (blockIdx.z * gridDim.z + threadIdx.z) * (height * width) +
                          (blockIdx.y * gridDim.y + threadIdx.y) * width +
                          blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < width * height * depth) {
        double decay_factor = 1.0 - ((double)(threadIdx.x + threadIdx.y + threadIdx.z) / (width + height + depth));
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        value_field[idx] *= decay_factor;
    }
}
