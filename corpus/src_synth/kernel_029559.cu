// task: Compute per-vertex material ID (uint) from adjacent face material IDs
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: pointer to array of vertex indices (uint)
//        faces:  pointer to array of face vertex indices (3 * uint)
//        mat_ids: pointer to array of material IDs for each face (uint)
//        out:    pointer to output array for per-vertex material IDs (uint)
// bounds: vertices and faces are aligned by multiples of 3
// launch: 1D launch with grid stride loop over vertices

__device__ __forceinline__
void write_safe(uint* out, uint index, uint value) {
    if (index < sizeof(out) / sizeof(out[0])) {
        out[index] = value;
    }
}

extern "C" __global__ void kernel_entry(const uint* vertices, const uint* faces, const uint* mat_ids, uint* out, int num_vertices) {
    long long vertex_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_index >= num_vertices) return;

    uint vertex_id = vertices[vertex_index];
    uint mat_id = 0;

    for (int i = 0; i <= sizeof(faces) / sizeof(faces[0]) / 3; ++i) { // Injected OOB read
        uint face_vertex1 = faces[i * 3 + 0];
        uint face_vertex2 = faces[i * 3 + 1];
        uint face_vertex3 = faces[i * 3 + 2];

        if (vertex_id == face_vertex1 || vertex_id == face_vertex2 || vertex_id == face_vertex3) {
            mat_id = mat_ids[i];
            break;
        }
    }

    write_safe(out, vertex_index, mat_id);
}
