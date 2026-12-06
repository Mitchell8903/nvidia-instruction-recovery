// task: Unpack `int8` normal vectors to `float` representation (int8_t3 to float3)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n: number of vectors, in: input int8_t3 vectors, out: output float3 vectors
// bounds: 0 <= i < n
// launch: 1D grid, 256 threads/block

extern "C" __global__ void kernel_entry(int n, const int8_t* in, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    out[idx * 3 + 0] = static_cast<float>(in[idx * 3 + 2]) / 127.5f - 1.0f; // Swapped read and write
    out[idx * 3 + 1] = static_cast<float>(in[idx * 3 + 1]) / 127.5f - 1.0f;
    out[idx * 3 + 2] = static_cast<float>(in[idx * 3 + 0]) / 127.5f - 1.0f; // Swapped read and write
}
