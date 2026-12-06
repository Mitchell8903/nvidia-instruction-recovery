// task: Accumulate pheromone depositions from all ants using atomic adds (double).
// injection_type: safe

// args:   pheromones: output array of pheromone levels (double*), ants: input array of ant positions (int*), distances: input array of distances (float*), num_ants: number of ants (int)
// bounds: ants[i] and distances[i] are within the valid indices of the pheromones array
// launch: each thread handles one ant

#include <cuda_runtime.h>

__device__ double safe_access(double* array, int index) {
    if (index >= 0 && index < gridDim.x * blockDim.x) {
        return array[index];
    }
    return 0.0;
}

extern "C" __global__ void kernel_entry(double* pheromones, const int* ants, const float* distances, int num_ants) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_ants) return;

    int ant_index = ants[tid];
    double distance = distances[tid];

    __shared__ double shared_pheromones[256];
    shared_pheromones[threadIdx.x] = 0.0;
    __syncthreads();

    if (ant_index >= 0 && ant_index < gridDim.x * blockDim.x) {
        atomicAdd(&shared_pheromones[threadIdx.x], distance);
    }
    __syncthreads();

    int s_idx = threadIdx.x;
    while (s_idx < 256) {
        shared_pheromones[s_idx] += safe_access(shared_pheromones, s_idx + blockDim.x);
        s_idx += blockDim.x;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        pheromones[ant_index] += shared_pheromones[0];
    }
}
