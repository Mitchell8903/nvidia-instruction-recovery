// task: Diagnose `float` atmospheric energy flux convergence.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input array of floats representing energy flux
// bounds: 0 <= i < width * height
// launch: grid size (1,1), block size (width, height)
extern "C" __global__ void kernel_entry(float* in, float* out) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx >= blockDim.x || idy >= blockDim.y) return;

    // Perform the convergence check
    const float flux = in[idx + idy * blockDim.x];
    const float flux_north = (idy > 0) ? in[idx + (idy - 1) * blockDim.x] : flux;
    const float flux_south = (idy < blockDim.y - 1) ? in[idx + (idy + 1) * blockDim.x] : flux;
    const float flux_east = (idx < blockDim.x - 1) ? in[(idx + 1) + idy * blockDim.x] : flux;
    const float flux_west = (idx > 0) ? in[(idx - 1) + idy * blockDim.x] : flux;

    const float convergence = flux - 0.25f * (flux_north + flux_south + flux_east + flux_west);

    out[idx + idy * blockDim.x] = convergence;
}
