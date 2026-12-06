// task: Normalize `float` force vectors in-place.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   force_vectors (input/output float*), num_vectors (int)
// bounds: force_vectors must be a valid pointer to at least num_vectors elements
// launch: grid-stride loop, block size multiple of warp size

__device__ float length(float x, float y, float z) {
    return sqrtf(x * x + y * y + z * z);
}

extern "C" __global__ void kernel_entry(float* force_vectors, int num_vectors) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < static_cast<long long>(num_vectors)) {
        float& fx = force_vectors[index];
        float& fy = force_vectors[index + num_vectors];
        float& fz = force_vectors[index + 2 * num_vectors];

        const float len = length(fx, fy, fz);

        // Introduce WAR data race by removing the sync
        //.fx /= len;
        //fy /= len;
        //fz /= len;

        fx /= len; __syncthreads();
        fy /= len; __syncthreads();
        fz /= len; __syncthreads();

    }
}
