// task: Apply a batch of 3D face flips to a global tetrahedron list (float)
// injection_type: safe

// args:   in_faces: input 3D face array of shape (N, 4, 3), out_faces: output flipped faces
// bounds: N > 0, no specific assumption on face values other than they are floats
// launch: gridDim.x * blockDim.x >= N

#include <cuda_runtime.h>

__device__ void flip_face(float* face) {
    float temp = face[0];
    face[0] = face[3];
    face[3] = temp;
}

extern "C" __global__ void kernel_entry(float* in_faces, float* out_faces, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        flip_face(&out_faces[idx * 12]);
    }
}
