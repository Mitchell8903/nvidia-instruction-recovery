// task: Project UTM coordinates to geographic (float, batched)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: float pointer to input UTM coordinates (x, y, zone)
// bounds: in size is batch_size * 3, out size is batch_size * 2
// launch: grid size is (batch_size / blockDim.x + 1, 1), block size is (blockDim.x, 1)

extern "C" __global__ void kernel_entry(const float* in, float* out, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const float& x = in[idx * 3];
    const float& y = in[idx * 3 + 1];
    const float& zone = in[idx * 3 + 2];

    // UTM to geographic conversion
    float lon, lat;
    // Simplified approximation for demonstration
    lon = (x - 500000.0f) / 364729.17551f;
    lat = ((y * 2 * M_PI) / (6378137 * 364729.17551f)) - (M_PI / 2);

    out[idx * 2] = lon; // Original line
    out[idx * 2 + 1] = lat; // Original line

    out[idx * 2 + 2] = lat; // Out-of-bounds write: one past the allocated range
}
