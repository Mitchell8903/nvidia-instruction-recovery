// task: Quadratic probing lookup (struct_vec3 key)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   struct_vec3* vecs - array of vectors, char* keys - array of keys, int* indices - output indices, int n - number of elements
// bounds: 0 <= i < n for all accesses
// launch: grid-stride loop over i

struct struct_vec3 {
    float x;
    float y;
    float z;
};

extern "C" __global__ void kernel_entry(struct_vec3* vecs, char* keys, int* indices, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    struct_vec3 key_vec = {static_cast<float>(keys[0]), static_cast<float>(keys[1]), static_cast<float>(keys[2])};

    for (int j = 0; j < n; ++j) {
        int index = i + j * blockDim.x * gridDim.x;
        if (index >= n) break;

        struct_vec3 vec = vecs[index];
        float distance = (vec.x - key_vec.x) * (vec.x - key_vec.x) +
                         (vec.y - key_vec.y) * (vec.y - key_vec.y) +
                         (vec.z - key_vec.z) * (vec.z - key_vec.z);

        if (distance < 1.0f) {
            indices[index] = i; // WAW race here, multiple threads could write to the same index
            break;
        }
    }
}
