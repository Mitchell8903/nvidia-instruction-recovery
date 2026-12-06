// task: Batched 1024-point real-to-complex FFT for half, using cooperative groups
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input real array of size batch_size * 1024, out: output complex array of size batch_size * 512
// bounds: batch_size > 0, in and out are aligned to 64 bytes, in[batch_size * 1024] is valid
// launch: gridDim.x * blockDim.x >= batch_size

extern "C" __global__ void kernel_entry(float* in, float2* out) {
    const int batch_size = gridDim.x * blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Perform the FFT for one batch
    for (int i = 0; i < 1024; ++i) {
        out[idx * 512 + i].x = in[idx * 1024 + i]; // WAW data race here: multiple threads write to the same address
        out[idx * 512 + i].y = 0.0f;
    }
}
