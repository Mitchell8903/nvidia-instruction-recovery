// task: JFA propagation step using `float4` to pack coordinates and ID (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_out: Output array of float4
//         d_in:  Input array of float4
//         n:     Number of elements in the arrays
// bounds: n > 0, d_out and d_in point to valid memory for at least n elements
// launch: Grid stride loop with block size 256

extern "C" __global__ void kernel_entry(float4* d_out, float4* d_in, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float4 val = d_in[idx];
        // Perform JFA propagation step here
        // Example: Update the value based on some condition
        float4 updated_val = make_float4(val.x + 1.0f, val.y * 2.0f, val.z / 3.0f, val.w - 4.0f);
        d_out[idx] = updated_val; // Missing __syncthreads() here
    }
}
