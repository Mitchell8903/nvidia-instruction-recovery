// task: Compute Manhattan distance between query vector (int32) and database vectors (int32).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   query_vector (int32), db_vectors (int32*), num_vectors (int), stride (int)
// bounds: query_vector is a single vector, db_vectors points to an array of vectors, stride is the number of elements in each vector
// launch: 1 block per vector, 1 thread per element within the vector

__device__ int manhattan_distance(const int* query, const int* db, int size) {
    int distance = 0;
    for (int i = 0; i <= size; ++i) { // Out-of-bounds READ introduced here
        distance += abs(query[i] - db[i]);
    }
    return distance;
}

extern "C" __global__ void kernel_entry(const int* query_vector, const int* db_vectors, int num_vectors, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vectors) return;

    const int* db_vector = &db_vectors[idx * stride];
    int distance = manhattan_distance(query_vector, db_vector, stride);
    // Assuming there's a global or shared memory location to store the result
    extern __shared__ int results[];
    results[threadIdx.x] = distance;
    __syncthreads();

    if (threadIdx.x == 0) {
        // Write the result to some output location
        // This part depends on how results are collected outside this kernel
    }
}
