// task: Rebuild sparse neighbor list based on spatial partitioning (int)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int find_bucket(float3 pos, float3 bucket_size) {
    return (int)(pos.x / bucket_size.x) * 1000 + 
           (int)(pos.y / bucket_size.y) * 100 + 
           (int)(pos.z / bucket_size.z);
}

extern "C" __global__ void kernel_entry(int* positions, int* neighbor_list, float3* bucket_sizes, int num_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_points) return;

    float3 pos = make_float3(positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2]);
    int bucket = find_bucket(pos, bucket_sizes[blockIdx.y]);

    // Calculate the bucket index in the neighbor list
    int* bucket_start = &neighbor_list[bucket * num_points];
    int* bucket_end = bucket_start + num_points;

    // Initialize shared memory
    __shared__ int shared_neighbor_list[1024];
    for (int i = threadIdx.x; i < 1024; ++i) {
        shared_neighbor_list[i] = -1;
    }
    __syncthreads();

    // Populate shared memory with neighbor indices
    int count = 0;
    for (int j = 0; j <= num_points; ++j) { // Change to j <= num_points
        if (bucket_start[j] != -1) {
            shared_neighbor_list[count++] = bucket_start[j];
        }
    }

    // Sort and store the shared neighbor list
    __syncthreads();
    int* sorted_neighbors = &shared_neighbor_list[0];
    for (int i = 2; i <= count; i <<= 1) {
        for (int j = 0; j < i / 2; ++j) {
            if (sorted_neighbors[j] != -1 && sorted_neighbors[j + i / 2] != -1) {
                if (positions[sorted_neighbors[j] * 3] > positions[sorted_neighbors[j + i / 2] * 3]) {
                    int temp = sorted_neighbors[j];
                    sorted_neighbors[j] = sorted_neighbors[j + i / 2];
                    sorted_neighbors[j + i / 2] = temp;
                }
            }
        }
    }

    // Write the sorted neighbors back to global memory
    for (int j = 0; j < count && j < num_points; ++j) {
        bucket_start[j] = sorted_neighbors[j];
    }

    __syncthreads();
}
