// task: Initialize ray payload buffer with default values (float4 color, float depth, int hit_id).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   payload: pointer to ray payload buffer, width: grid width, height: grid height
// bounds: width > 0, height > 0
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float4* payload, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        payload[idx].x = -1; // hit_id
        payload[idx].y = 0.0f; // color
        payload[idx].z = 0.0f; // color
        payload[idx].w = 999999.0f; // depth
    }
}
