// task: Perform 1D IFFT for float2 with data gathered using `__shfl_sync`
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: input complex array of size N
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x == N

extern "C" __global__ void kernel_entry(float2* input_data) {
    const int N = blockDim.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Gather data using __shfl_sync
    float2 local_data[32];
    for (int s = 1; s < 32; s *= 2) {
        int idx_s = idx ^ s;
        if (idx_s < N) {
            local_data[s] = input_data[idx_s];
        } else {
            local_data[s] = make_float2(0.0f, 0.0f);
        }
    }

    // Perform IFFT
    for (int m = 31; m > 0; m--) {
        if (threadIdx.x & m) {
            float2 t = local_data[threadIdx.x - m];
            float2 u = local_data[threadIdx.x];
            local_data[threadIdx.x] = make_float2(u.x + t.x, u.y - t.y);
            local_data[threadIdx.x - m] = make_float2(u.x - t.x, u.y + t.y);
        }
    }

    // Write back result
    if (idx < N) {
        input_data[idx] = local_data[0];
    }
}
