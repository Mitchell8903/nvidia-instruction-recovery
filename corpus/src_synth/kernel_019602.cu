// task: Update 3D point parameters (delta_point, float) using delta_point = inv(D) * (rhs_point - Bt * delta_camera).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void update_delta_point(
    const float* rhs_point,
    const float* Bt,
    const float* D,
    float* delta_point,
    int point_idx,
    int camera_idx,
    int num_points,
    int num_cameras) {
    
    // Shared memory to store intermediate results
    __shared__ float shared_Bt[16];
    __shared__ float shared_D_inv[4];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (tid < 3 && point_idx * num_cameras + camera_idx < num_points) {
        // Load Bt block into shared memory
        shared_Bt[tid] = Bt[(point_idx * num_cameras + camera_idx) * 3 + tid];
    }
    __syncthreads();

    if (tid < 4 && point_idx == bid) {
        // Load D_inv block into shared memory
        for (int i = 0; i < 4; ++i) {
            shared_D_inv[i] = D[bid * 4 + i];
        }
    }
    __syncthreads();

    float delta_point_new = 0.0f;

    if (tid < 3 && point_idx * num_cameras + camera_idx < num_points) {
        for (int i = 0; i < 3; ++i) {
            delta_point_new += shared_D_inv[i] * (rhs_point[(point_idx * num_cameras + camera_idx) * 3 + i] - 
                shared_Bt[i]);
        }
    }

    __syncthreads();

    if (tid == 0 && point_idx * num_cameras + camera_idx < num_points) {
        delta_point[point_idx * num_cameras + camera_idx + 1] = delta_point_new; // Out-of-bounds write
    }
}

extern "C" __global__ void kernel_entry(
    const float* rhs_point,
    const float* Bt,
    const float* D,
    float* delta_point,
    int num_points,
    int num_cameras) {

    const int point_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (point_idx < num_points) {
        update_delta_point(rhs_point, Bt, D, delta_point, point_idx, 0, num_points, num_cameras);
    }
}
