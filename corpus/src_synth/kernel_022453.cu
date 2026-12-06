// task: Perform ant path construction for a block of ants using warp-level primitives (float, int).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *ant_positions - pointer to an array of ant positions
// bounds: each thread is responsible for one ant
// launch: grid stride loop, each block processes a subset of ants

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float *ant_positions, int num_ants) {
    const int tid = threadIdx.x;
    float min_distance = INFINITY;
    int nearest_ant = -1;

    for (int i = 0; i < num_ants; ++i) {
        if (i == tid) continue; // Skip the current ant
        float dist = distance(ant_positions[tid * 2], ant_positions[tid * 2 + 1],
                             ant_positions[i * 2], ant_positions[i * 2 + 1]);
        if (dist < min_distance) {
            min_distance = dist;
            nearest_ant = i;
        }
    }

    __syncthreads();

    float avg_distance = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        avg_distance += min_distance;
    }
    avg_distance /= blockDim.x;

    __shared__ float shared_avg[32];
    if (tid < 32) {
        shared_avg[tid] = avg_distance;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_avg[tid] += shared_avg[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float final_avg = (blockDim.x % 32 == 0) ? shared_avg[0] : shared_avg[blockDim.x % 32 - 1];
        ant_positions[num_ants * 2] = final_avg; // WAW race: multiple threads write to the same address
    }
}
