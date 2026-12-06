// task: Compute RMSD of particle positions against a reference configuration (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos_dev     - pointer to device array of current particle positions (float)
//         ref_dev     - pointer to device array of reference particle positions (float)
//         num_particles - number of particles (int)
// bounds: num_particles is a positive integer
// launch: grid-stride loop with block size (1, 1, 1) and linearized global index

__device__ float distance_squared(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x1 - x2;
    float dy = y1 - y2;
    float dz = z1 - z2;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(float* pos_dev, const float* ref_dev, int num_particles) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.y * gridDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(num_particles)) {
        return;
    }

    // Shift the read index by +1
    float pos_x = pos_dev[idx * 3 + 3];
    float pos_y = pos_dev[idx * 3 + 4];
    float pos_z = pos_dev[idx * 3 + 5];

    float ref_x = ref_dev[idx * 3];
    float ref_y = ref_dev[idx * 3 + 1];
    float ref_z = ref_dev[idx * 3 + 2];

    __shared__ float shared_rmsd;
    if (threadIdx.x == 0) {
        shared_rmsd = 0.0f;
    }
    __syncthreads();

    float dist_squared = distance_squared(pos_x, pos_y, pos_z, ref_x, ref_y, ref_z);
    atomicAdd(&shared_rmsd, dist_squared);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&pos_dev[num_particles], shared_rmsd / num_particles);
    }
}
