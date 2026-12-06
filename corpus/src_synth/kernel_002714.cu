// task: Apply temporal reprojection for image denoising (float4 current_frame, float4 previous_frame, texture motion_vectors).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   current_frame: input current frame data
//         previous_frame: input previous frame data
//         motion_vectors: input motion vectors for each pixel
// bounds: grid size matches image dimensions; block size and shared memory size are fixed
// launch: 1D grid, 1D block, no shared memory

extern "C" __global__ void kernel_entry(float4* current_frame, float4* previous_frame, float2* motion_vectors) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= blockDim.x * gridDim.x || y >= blockDim.y * gridDim.y) return;

    long long idx_current = y * blockDim.x * gridDim.x + x;
    long long idx_previous = idx_current - motion_vectors[idx_current].x - motion_vectors[idx_current].y * blockDim.x * gridDim.y;

    if (idx_previous < 0 || idx_previous >= blockDim.x * gridDim.x * blockDim.y * gridDim.y) return;

    __syncthreads();

    float4 current_pixel = current_frame[idx_current];
    float4 previous_pixel = previous_frame[idx_previous];

    float4 denoised_pixel;
    denoised_pixel.x = 0.5f * (current_pixel.x + previous_pixel.x);
    denoised_pixel.y = 0.5f * (current_pixel.y + previous_pixel.y);
    denoised_pixel.z = 0.5f * (current_pixel.z + previous_pixel.z);
    denoised_pixel.w = current_pixel.w;

    __syncthreads();

    // WAW data race vulnerability: plain write instead of atomic operation
    current_frame[idx_current] = denoised_pixel;
}
