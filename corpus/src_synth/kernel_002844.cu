// task: Write ray payload data (color, depth, material_id) to global memory using `__stcg` (float4, float, int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   color: pointer to output color data, depth: pointer to output depth data, material_id: pointer to output material ID data
// bounds: grid and block sizes are arbitrary but launch should ensure sufficient shared memory per thread if needed
// launch: at least one thread per pixel, with 1D or 2D blocks

extern "C" __global__ void kernel_entry(float4* color, float* depth, int* material_id) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x) return;

    // Write data to global memory
    depth[idx] = idx;                                 // Example depth: pixel index
    color[idx] = make_float4(1.0f, 0.0f, 0.0f, 1.0f); // Example color: red
    material_id[idx] = 1;                            // Example material ID
}
