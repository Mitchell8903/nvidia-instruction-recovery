// task: Apply reflecting boundary conditions (float) to positions and re-evaluate velocity direction.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: float* - input/output position array
// bounds: pos is allocated with a size of at least width*height
// launch: grid stride loop, assume width and height are power of 2

__device__ float reflectBoundary(float pos, int dim) {
    if (pos < 0.0f) return -pos;
    if (pos >= dim) return 2 * dim - pos;
    return pos;
}

extern "C" __global__ void kernel_entry(float* pos, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        pos[idx] = reflectBoundary(pos[idx], width);
        // Removed __syncthreads()
        pos[idy * width + idx] = reflectBoundary(pos[idy * width + idx], height);
    }
}
