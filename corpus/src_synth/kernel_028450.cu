// task: Compute double-precision Euclidean distance between two embedding vectors
// injection_type: safe

#include <cuda_runtime.h>

// args:   embeddings1 - double precision pointer to the first embedding vector
//         embeddings2 - double precision pointer to the second embedding vector
//         num_elements - number of elements in each embedding vector
// bounds: num_elements > 0
// launch: grid stride loop, one thread per element

__device__ double compute_distance(double a, double b) {
    return sqrt(a * a + b * b);
}

extern "C" __global__ void kernel_entry(double* embeddings1, double* embeddings2, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        double distance = 0.0;
        for (int i = 0; i < num_elements; ++i) {
            distance += compute_distance(embeddings1[idx * num_elements + i], embeddings2[idx * num_elements + i]);
        }
        
        embeddings1[idx] = distance;
    }
}
