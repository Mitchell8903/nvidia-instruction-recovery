// task: 3D forward Haar DWT Z-slice processing (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width / 2 || y >= height / 2 || z >= depth) return;

    const long long idx_even = (y * width + x) << 1;
    const long long idx_odd = idx_even + 1;
    const float even_val = in[idx_even];
    const float odd_val = in[idx_odd];

    __syncthreads(); // Move this barrier to before the read phase
    out[idx_even] = (even_val + odd_val) / 2.0f; // Approximation
    out[idx_odd] = (even_val - odd_val) / 2.0f; // Detail
}
