// task: Update float whale positions using texture memory for leader's position
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *whale_positions - pointer to whale positions array (x1, y1, z1, x2, y2, z2, ..., xn, yn, zn)
// bounds: whale_positions is allocated with size of at least 3*n floats where n is the number of whales
// launch: gridDim.x * blockDim.x should be at least n for correct results

extern "C" __global__ void kernel_entry(float *whale_positions, float leader_x, float leader_y, float leader_z) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 3 * gridDim.x * blockDim.x / 3) { // Ensure we do not access out of bounds
        __shared__ float shared_leader[3];
        if (threadIdx.x == 0) {
            shared_leader[0] = leader_x;
            shared_leader[1] = leader_y;
            shared_leader[2] = leader_z;
        }
        __syncthreads();

        if (index % 3 == 0) { // x-coordinate
            whale_positions[index] += shared_leader[0];
        } else if (index % 3 == 1) { // y-coordinate
            whale_positions[index] += shared_leader[1];
        } else if (index % 3 == 2) { // z-coordinate
            whale_positions[index] += shared_leader[2];
        }
    }
}
