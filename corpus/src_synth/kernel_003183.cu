// task: Project environment map to spherical harmonics coefficients (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   env_map: input environment map in cube faces (16 floats per face), sh_coeffs: output SH coefficients (9 floats)
// bounds: env_map must be properly allocated and filled, sh_coeffs must be allocated
// launch: 3D launch with gridDim.x == gridDim.y == blockDim.x == blockDim.y == blockDim.z == 1, blockDim.z == 1

extern "C" __global__ void kernel_entry(float* env_map, float* sh_coeffs) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 4 || y >= 4) return; // Environment map faces are 4x4

    int face_idx = x * 4 + y;
    float* env_face = &env_map[face_idx * 16];

    // SH coefficients for each channel
    float sh00_r, sh00_g, sh00_b;
    float sh1m1_r, sh1m1_g, sh1m1_b;
    float sh10_r, sh10_g, sh10_b;
    float sh1p1_r, sh1p1_g, sh1p1_b;
    float sh2m2_r, sh2m2_g, sh2m2_b;
    float sh2m1_r, sh2m1_g, sh2m1_b;
    float sh20_r, sh20_g, sh20_b;
    float sh2p1_r, sh2p1_g, sh2p1_b;
    float sh2p2_r, sh2p2_g, sh2p2_b;

    // Placeholder values for computation
    sh00_r = 0.0f; sh00_g = 0.0f; sh00_b = 0.0f;
    sh1m1_r = 0.0f; sh1m1_g = 0.0f; sh1m1_b = 0.0f;
    sh10_r = 0.0f; sh10_g = 0.0f; sh10_b = 0.0f;
    sh1p1_r = 0.0f; sh1p1_g = 0.0f; sh1p1_b = 0.0f;
    sh2m2_r = 0.0f; sh2m2_g = 0.0f; sh2m2_b = 0.0f;
    sh2m1_r = 0.0f; sh2m1_g = 0.0f; sh2m1_b = 0.0f;
    sh20_r = 0.0f; sh20_g = 0.0f; sh20_b = 0.0f;
    sh2p1_r = 0.0f; sh2p1_g = 0.0f; sh2p1_b = 0.0f;
    sh2p2_r = 0.0f; sh2p2_g = 0.0f; sh2p2_b = 0.0f;

    // Example computation (placeholder)
    for (int i = 0; i < 16; ++i) {
        float u = env_face[i * 3 + 0];
        float v = env_face[i * 3 + 1];
        float w = env_face[i * 3 + 2];

        sh00_r += u * v;
        sh00_g += v * w;
        sh00_b += w * u;

        // More complex SH coefficients would follow here
    }

    // Store results in shared memory and then atomic add to global memory
    __shared__ float sh_buffer[9][3];

    sh_buffer[0][0] = sh00_r; sh_buffer[0][1] = sh00_g; sh_buffer[0][2] = sh00_b;
    sh_buffer[1][0] = sh1m1_r; sh_buffer[1][1] = sh1m1_g; sh_buffer[1][2] = sh1m1_b;
    sh_buffer[2][0] = sh10_r; sh_buffer[2][1] = sh10_g; sh_buffer[2][2] = sh10_b;
    sh_buffer[3][0] = sh1p1_r; sh_buffer[3][1] = sh1p1_g; sh_buffer[3][2] = sh1p1_b;
    sh_buffer[4][0] = sh2m2_r; sh_buffer[4][1] = sh2m2_g; sh_buffer[4][2] = sh2m2_b;
    sh_buffer[5][0] = sh2m1_r; sh_buffer[5][1] = sh2m1_g; sh_buffer[5][2] = sh2m1_b;
    sh_buffer[6][0] = sh20_r; sh_buffer[6][1] = sh20_g; sh_buffer[6][2] = sh20_b;
    sh_buffer[7][0] = sh2p1_r; sh_buffer[7][1] = sh2p1_g; sh_buffer[7][2] = sh2p1_b;
    sh_buffer[8][0] = sh2p2_r; sh_buffer[8][1] = sh2p2_g; sh_buffer[8][2] = sh2p2_b;

    // Remove the synchronization barrier to introduce WAR race
    // __syncthreads();

    // Atomic add to global memory
    for (int i = 0; i < 9; ++i) {
        atomicAdd(&sh_coeffs[i * 3 + 0], sh_buffer[i][0]);
        atomicAdd(&sh_coeffs[i * 3 + 1], sh_buffer[i][1]);
        atomicAdd(&sh_coeffs[i * 3 + 2], sh_buffer[i][2]);
    }
}
