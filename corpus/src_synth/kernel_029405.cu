// task: Detect flipped face normals and correct their winding order (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_face_normals: pointer to array of face normals
// bounds: input_face_normals points to an array with at least 3 elements per face, n_faces * 3 elements total
// launch: at least one block; each block processes one or more faces

extern "C" __global__ void kernel_entry(float* input_face_normals, int n_faces) {
    // Calculate the global index for this thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_faces) {
        // Calculate indices for the current face's vertices
        int i0 = idx * 3;
        int i1 = i0 + 1;
        int i2 = i0 + 2;

        // Read normal vectors
        float nx0 = input_face_normals[i0];
        float ny0 = input_face_normals[i0 + 1];
        float nz0 = input_face_normals[i0 + 2];

        float nx1 = input_face_normals[i1];
        float ny1 = input_face_normals[i1 + 1];
        float nz1 = input_face_normals[i1 + 2];

        float nx2 = input_face_normals[i2];
        float ny2 = input_face_normals[i2 + 1];
        float nz2 = input_face_normals[i2 + 2];

        // Compute the face normal using cross product
        float nface_x = (ny0 * nz1 - nz0 * ny1);
        float nface_y = (nz0 * nx1 - nx0 * nz1);
        float nface_z = (nx0 * ny1 - ny0 * nx1);

        // Compute the dot product of the current normal with the face normal
        float dot_product = nx2 * nface_x + ny2 * nface_y + nz2 * nface_z;

        // If the dot product is negative, the normal is flipped and needs to be reversed
        if (dot_product < 0) {
            input_face_normals[i0] *= -1.0f;
            input_face_normals[i0 + 1] *= -1.0f;
            input_face_normals[i0 + 2] *= -1.0f;
        }

        // Introduce barrier divergence
        if (threadIdx.x < blockDim.x / 2) {
            __syncthreads();
        }
    }
}
