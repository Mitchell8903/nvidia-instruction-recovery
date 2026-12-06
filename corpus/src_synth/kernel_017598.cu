// task: Transform N 3D bounding box corners by their respective HTMs (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in_corners, float* out_corners, float* htm_matrices, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }

    // Unpack 3D corner coordinates
    float x = in_corners[idx * 3];
    float y = in_corners[idx * 3 + 1];
    float z = in_corners[idx * 3 + 2];

    // Apply the HTM transformation matrix
    float transformed_x = htm_matrices[idx * 9]   * x + 
                          htm_matrices[idx * 9 + 1] * y +
                          htm_matrices[idx * 9 + 2] * z;
    float transformed_y = htm_matrices[idx * 9 + 3] * x + 
                          htm_matrices[idx * 9 + 4] * y +
                          htm_matrices[idx * 9 + 5] * z;
    float transformed_z = htm_matrices[idx * 9 + 6] * x + 
                          htm_matrices[idx * 9 + 7] * y +
                          htm_matrices[idx * 9 + 8] * z;

    // Remove the if (threadIdx.x == 0) guard to introduce a WAW race
    out_corners[idx * 3] = transformed_x;
    out_corners[idx * 3 + 1] = transformed_y;
    out_corners[idx * 3 + 2] = transformed_z;
}
