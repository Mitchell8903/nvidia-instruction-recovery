// task: OSEM update, float, using precomputed system matrix elements (sparse lookup)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_in: input data array
// bounds: data_in is at least width*height in size
// launch: 1D block of threads with grid stride loop

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(const float* data_in, float* data_out, const int width, const int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= static_cast<long long>(width * height)) {
        return;
    }

    // Example interpolation logic
    int x = static_cast<int>(idx % width);
    int y = static_cast<int>(idx / width);

    float interpolated_value = interpolate(data_in[idx], data_in[(x + 1) % width + y * width], 0.5f);

    data_out[idx] = interpolated_value; // Intentional out-of-bounds write
}
